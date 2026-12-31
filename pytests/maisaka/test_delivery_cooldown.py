"""发送冷却不创建定时重试，消息仍进入上下文。"""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, Mock

import asyncio
import pytest

from src.chat.message_receive.chat_manager import BotChatSession
from src.chat.message_receive.message import SessionMessage
from src.common.data_models.mai_message_data_model import MessageInfo, UserInfo
from src.common.data_models.message_component_data_model import MessageSequence, TextComponent
from src.config.config import global_config
from src.core.chat_pause import chat_pause_state
from src.core.tooling import ToolExecutionResult
from src.llm_models.payload_content.context_item import ContextItemMeta, ContextToolCall, FunctionCallItem
from src.maisaka import delivery_cooldown
from src.maisaka.builtin_tool.reply import get_tool_spec
from src.maisaka.chat_loop_service import ChatResponse
from src.maisaka.context.messages import ReferenceMessage
from src.maisaka.delivery_cooldown import DeliveryCooldown, counts_as_failure
from src.maisaka.focus.context import FocusCheckpointStore, FocusContextEntry
from src.maisaka.focus.group_runtime import FocusGroupRuntime
from src.maisaka.runtime import MaisakaHeartFlowChatting, chat_manager, focus_mode_manager
from src.platform_io import DeliveryBatch, DeliveryReceipt, DeliveryStatus, RouteKey


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    now = Mock(return_value=1000)
    monkeypatch.setattr(delivery_cooldown, "monotonic", now)
    timing = global_config.chat.reply_timing
    monkeypatch.setattr(timing, "delivery_cooldown_enabled", True)
    monkeypatch.setattr(timing, "delivery_failure_threshold", 3)
    monkeypatch.setattr(timing, "delivery_cooldown_initial_seconds", 30)
    monkeypatch.setattr(timing, "delivery_cooldown_max_seconds", 300)
    return now


def test_cooldown_backoff_and_expiry(clock: Mock) -> None:
    state = DeliveryCooldown()
    assert not state.record_failure()
    assert not state.record_failure()
    for delay in (30, 60, 120, 240, 300, 300):
        assert state.record_failure()
        assert state.blocked and state.delay == delay
        clock.return_value += delay
        assert not state.blocked
    clock.return_value += 3600
    assert not state.record_failure()
    assert state.failures == 1 and state.delay == 0


@pytest.mark.parametrize(
    ("status", "reason", "counts"),
    [
        (DeliveryStatus.FAILED, "bot_muted", True),
        (DeliveryStatus.FAILED, "proactive_send_not_allowed", False),
        (DeliveryStatus.FAILED, None, True),
        (DeliveryStatus.DROPPED, None, False),
        (DeliveryStatus.SENT, None, False),
    ],
)
def test_delivery_receipts(status: DeliveryStatus, reason: Optional[str], counts: bool) -> None:
    key = RouteKey(platform="other", account_id="bot")
    batch = DeliveryBatch("id", key)
    assert not counts_as_failure(batch)
    receipt = DeliveryReceipt("id", key, status, metadata={"failure_reason": reason})
    batch.receipts.append(receipt)
    assert counts_as_failure(batch) is counts
    receipt.metadata["partial_delivery"] = True
    assert not counts_as_failure(batch)
    receipt.metadata.clear()
    receipt.metadata["delivery_attempted"] = False
    assert not counts_as_failure(batch)
    batch.receipts.append(DeliveryReceipt("id", key, DeliveryStatus.FAILED))
    batch.receipts.append(DeliveryReceipt("id", key, DeliveryStatus.SENT))
    assert not counts_as_failure(batch)


def _chat(monkeypatch: pytest.MonkeyPatch, sid: str) -> MaisakaHeartFlowChatting:
    session = BotChatSession(
        session_id=sid,
        platform="qq",
        account_id="bot",
        group_id=sid if sid != "C" else "",
        user_id="user" if sid == "C" else "",
    )
    monkeypatch.setitem(chat_manager.sessions, sid, session)
    monkeypatch.setattr(focus_mode_manager, "_reconcile_member", AsyncMock())
    for name in (
        "_emit_monitor_session_start",
        "_register_tool_providers",
        "_ensure_background_tasks_running",
        "_emit_monitor_message_ingested",
        "_update_stage_status",
    ):
        monkeypatch.setattr(MaisakaHeartFlowChatting, name, Mock())
    chat = MaisakaHeartFlowChatting(sid)
    chat._running = True
    monkeypatch.setattr(chat, "_get_effective_reply_frequency", lambda: 1.0)
    monkeypatch.setattr(chat, "_get_message_debounce_mode", lambda: "off")
    monkeypatch.setattr(chat._reasoning_engine, "_emit_flow_step", AsyncMock())
    return chat


def _message(mid: str, *, at: bool = True) -> SessionMessage:
    now = datetime.now()
    message = SessionMessage(message_id=mid, timestamp=now, received_at=now, platform="qq")
    message.session_id = "A"
    message.message_info = MessageInfo(user_info=UserInfo(user_id="user", user_nickname="User"))
    message.is_at = at
    message.raw_message = MessageSequence([TextComponent("在吗")])
    message.processed_plain_text = "在吗"
    return message


@pytest.mark.asyncio
async def test_silent_input_does_not_replay_or_clear_manual_pause(clock: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _chat(monkeypatch, "A")
    cooldown = chat.delivery_cooldown
    for _ in range(3):
        cooldown.record_failure()
    await chat.register_message(_message("during"))
    engine = chat._reasoning_engine
    turn = await engine._prepare_turn_start_context(chat._internal_turn_queue.get_nowait())
    assert turn.silent_reply_frequency
    await engine._handle_silent_turn(
        cached_messages=turn.cached_messages, timeout_triggered=False, proactive_triggered=False
    )
    assert chat.find_source_message_by_id("during") is not None
    assert not chat._has_pending_messages() and not chat._has_forced_turn_trigger()
    clock.return_value += 30
    assert chat._internal_turn_queue.empty()
    await chat.register_message(_message("after"))
    turn = await engine._prepare_turn_start_context(chat._internal_turn_queue.get_nowait())
    assert not turn.silent_reply_frequency
    assert [msg.message_id for msg in turn.cached_messages] == ["after"]
    monkeypatch.setitem(chat_pause_state._sessions, "A", True)
    cooldown.reset()
    assert chat_pause_state.is_paused("A", True)


@pytest.mark.asyncio
async def test_cooling_turn_reschedules_late_input(clock: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _chat(monkeypatch, "A")
    for _ in range(3):
        chat.delivery_cooldown.record_failure()
    chat._consecutive_wait_count = 2
    await chat.register_message(_message("during"))
    engine = chat._reasoning_engine
    turn = await engine._prepare_turn_start_context(chat._internal_turn_queue.get_nowait())
    assert turn.silent_reply_frequency

    async def receive_while_trimming(*args, **kwargs) -> None:
        clock.return_value += 31
        await chat.register_message(_message("late"))

    monkeypatch.setattr(engine, "_post_process_chat_history_after_cycle", receive_while_trimming)
    await engine._handle_silent_turn(
        cached_messages=turn.cached_messages, timeout_triggered=False, proactive_triggered=False
    )
    assert chat._internal_turn_queue.qsize() == 1
    assert chat._consecutive_wait_count == 2
    following = await engine._prepare_turn_start_context(chat._internal_turn_queue.get_nowait())
    assert not following.silent_reply_frequency
    assert [m.message_id for m in following.cached_messages] == ["late"]
    chat._message_turn_scheduler.close()


@pytest.mark.asyncio
async def test_input_queued_before_expiry_stays_silent(clock: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _chat(monkeypatch, "A")
    for _ in range(3):
        chat.delivery_cooldown.record_failure()
    clock.return_value += 29
    await chat.register_message(_message("before-expiry"))
    clock.return_value += 2
    turn = await chat._reasoning_engine._prepare_turn_start_context(chat._internal_turn_queue.get_nowait())
    assert turn.silent_reply_frequency
    assert chat.find_source_message_by_id("before-expiry") is not None


@pytest.mark.asyncio
async def test_probe_is_not_a_timer_wakeup(clock: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _chat(monkeypatch, "A")
    monkeypatch.setattr(global_config.chat.reply_timing, "delivery_cooldown_initial_seconds", 120)
    for _ in range(3):
        chat.delivery_cooldown.record_failure()
    clock.return_value += 60
    await chat.register_message(_message("probe"))
    assert not chat.delivery_cooldown.blocked
    assert not chat._message_turn_scheduler.allows_timed_wakeup
    clock.return_value += 60
    assert chat._message_turn_scheduler.allows_timed_wakeup
    assert not chat.delivery_cooldown.take_probe()


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting_sid", ["A", "B"])
@pytest.mark.parametrize("all_cooling", [True, False])
async def test_focus_wait_depends_on_group_not_waiting_session(
    clock: Mock, monkeypatch: pytest.MonkeyPatch, waiting_sid: str, all_cooling: bool
) -> None:
    group = FocusGroupRuntime("cooldown")
    monkeypatch.setattr(group, "is_member_valid", lambda member: member._running)
    monkeypatch.setattr(group, "_ensure_worker", Mock())
    monkeypatch.setattr(group, "_schedule_checkpoint", Mock())
    monkeypatch.setattr(group, "checkpoint", AsyncMock())
    monkeypatch.setattr(group, "publish_monitor_session", AsyncMock())
    monkeypatch.setattr(global_config.chat.reply_timing, "delivery_cooldown_initial_seconds", 120)
    for sid in ("A", "B"):
        member = _chat(monkeypatch, sid)
        member._focus_group = group
        group.members[sid] = member
        if sid == "A" or all_cooling:
            for _ in range(3):
                member.delivery_cooldown.record_failure()
    clock.return_value += 60
    # 新 @ 只放行 A 的本次试探，不给整组增加定时唤醒资格。
    await group.members["A"].register_message(_message("probe"))
    assert group._take_pending_inputs()
    result = ToolExecutionResult("wait", success=True, metadata={"wait_seconds": 1})
    group._apply_wait_control(result, waiting_sid)
    assert result.metadata["pause_execution"]
    if all_cooling:
        assert result.metadata["wait_seconds"] is None
        assert "冷却" in result.get_history_content()
        assert group._consecutive_waits == 0
    else:
        assert group._wait_session_id == waiting_sid and group._wait_until is not None
        assert group._consecutive_waits == 1
        # 唯一未冷却的 B 离开后，既不能留着计时器，也不能生成等待结束事件。
        await group.remove_member("B", clear_context=False)
    assert group._wait_until is None and group._wait_session_id is None
    assert not group._pending


@pytest.mark.asyncio
@pytest.mark.parametrize("cooling", [True, False])
async def test_focus_timer_rechecks_cooldown_on_expiry(
    clock: Mock, monkeypatch: pytest.MonkeyPatch, cooling: bool
) -> None:
    group = FocusGroupRuntime("cooldown")
    chat = _chat(monkeypatch, "A")
    chat._focus_group = group
    group.members["A"] = chat
    idle = asyncio.Event()
    monkeypatch.setattr(group, "is_member_valid", lambda member: True)
    monkeypatch.setattr(group, "_set_stage", Mock())
    monkeypatch.setattr(group, "_publish_monitor_stage", lambda *_: idle.set())
    monkeypatch.setattr(group, "checkpoint", AsyncMock())
    # 模拟 Planner 消费本次等待结束事件，不在恢复队列中留下未确认的进度。
    run_turn = AsyncMock(side_effect=group._pending.clear)
    monkeypatch.setattr(group, "_run_turn", run_turn)
    group._apply_wait_control(ToolExecutionResult("wait", success=True, metadata={"wait_seconds": 0}), "A")
    assert group._wait_until is not None
    if cooling:
        for _ in range(3):
            chat.delivery_cooldown.record_failure()
    group._ensure_worker()
    try:
        await asyncio.wait_for(idle.wait(), timeout=2)
        assert group._wait_until is None and group._wait_session_id is None
        assert run_turn.await_count == (0 if cooling else 1)
    finally:
        await group._cancel_worker()


@pytest.mark.asyncio
async def test_focus_checkpoint_preserves_other_wait_and_silent_history(
    clock: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    group = FocusGroupRuntime("cooldown")
    group._store = FocusCheckpointStore(group.scope_id, tmp_path)
    monkeypatch.setattr(group, "_schedule_checkpoint", Mock())
    monkeypatch.setattr(focus_mode_manager, "is_enabled_for_session", lambda *args, **kwargs: True)
    monkeypatch.setattr(focus_mode_manager, "get_focus_scope_key", lambda sid: group.scope_id)
    for sid in ("A", "B"):
        chat = _chat(monkeypatch, sid)
        chat._focus_group = group
        group.members[sid] = chat
    a = group.members["A"]
    for _ in range(3):
        a.delivery_cooldown.record_failure()
    group.entries.append(
        FocusContextEntry([ReferenceMessage(content="共享背景", timestamp=datetime.now())], {"A", "B"})
    )
    group._wait_session_id = "B"
    group._wait_until = 1234
    await a.register_message(_message("cooling"))
    await group.checkpoint()
    restored = FocusGroupRuntime(group.scope_id)
    restored._store = group._store
    assert await restored.restore() == {"A", "B"}
    assert restored.entries[0].session_ids == {"A", "B"}
    assert len(restored.history) == 2 and not restored.entries[-1].progress
    assert (restored._wait_session_id, restored._wait_until) == ("B", 1234)


@pytest.mark.asyncio
async def test_focus_cooling_member_is_context_only(clock: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    group = FocusGroupRuntime("cooldown")
    worker = Mock()
    monkeypatch.setattr(group, "_ensure_worker", worker)
    monkeypatch.setattr(group, "_schedule_checkpoint", Mock())
    monkeypatch.setattr(group, "is_member_valid", lambda _: True)
    spec = get_tool_spec()
    invoked = []
    for sid in ("A", "B", "C"):
        chat = _chat(monkeypatch, sid)
        chat._focus_group = group
        group.members[sid] = chat
        registry = SimpleNamespace(
            list_tools=AsyncMock(return_value=[spec]),
            get_tool_spec=AsyncMock(return_value=spec),
            invoke=AsyncMock(return_value=ToolExecutionResult("reply", success=True)),
        )
        invoked.append(registry.invoke)
        monkeypatch.setattr(chat, "_tool_registry", registry)
    a = group.members["A"]
    for _ in range(3):
        a.delivery_cooldown.record_failure()
    group._wait_until = 1234
    await a.register_message(_message("blocked"))
    worker.assert_not_called()
    assert not group._event.is_set() and group._wait_until == 1234
    group._take_pending_inputs()
    assert len(group.history) == 1 and not group.entries[0].progress
    assert not await group.unprocessed_messages("A")
    (route,) = await group.tools.refresh()
    assert route.parameters_schema
    assert route.parameters_schema["properties"]["session_id"]["enum"] == ["B", "C"]
    monkeypatch.setattr(group, "_set_stage", Mock())
    monkeypatch.setattr(group, "_emit_response", AsyncMock())
    for chat in group.members.values():
        monkeypatch.setattr(chat._reasoning_engine, "_record_tool_execution_effects", AsyncMock())
    # 模型仍可能输出冷却中的目标。拒绝 A 必须保留 B 和 C 已安排的回复和下一轮规划。
    response = ChatResponse(
        output_items=tuple(
            FunctionCallItem(
                meta=ContextItemMeta.create(logical_turn_id="turn"),
                tool_call=ContextToolCall.create(
                    call_id=sid, func_name="reply", args={"session_id": sid, "chat_anlyze": "回答"}
                ),
            )
            for sid in ("A", "B", "C")
        ),
        request_messages=[],
        selected_history_count=0,
        tool_count=3,
        prompt_tokens=0,
        built_message_count=0,
        completion_tokens=0,
        total_tokens=0,
    )
    group._wait_until = None
    batch = FocusContextEntry([], set(group.members))
    monitor, paused = await group._execute_tools(response, response.tool_calls, batch, group._generation)
    assert [item["success"] for item in monitor] == [False, True, True]
    assert not paused and len(batch.messages) == 3
    assert [invoke.await_count for invoke in invoked] == [0, 1, 1]
    assert a.delivery_cooldown.blocked
    assert a.delivery_cooldown.failures == 3
    clock.return_value += 30
    await a.register_message(_message("new"))
    worker.assert_called_once()
    assert group._event.is_set()
    (route,) = await group.tools.refresh()
    assert route.parameters_schema
    assert route.parameters_schema["properties"]["session_id"]["enum"] == ["A", "B", "C"]

    checkpoint_entries = []

    async def rejected(*args: object) -> ToolExecutionResult:
        await a.register_message(_message("late"))
        checkpoint_entries.extend(group._pending)
        a.delivery_cooldown.record_failure()
        return ToolExecutionResult("reply", success=False, metadata={"pause_execution": True})

    group._take_pending_inputs()
    invoked[0].side_effect = rejected
    batch = FocusContextEntry([], set(group.members))
    _, paused = await group._execute_tools(response, response.tool_calls, batch, group._generation)
    assert not paused and [invoke.await_count for invoke in invoked] == [1, 2, 2]
    assert a.delivery_cooldown.blocked and not group._pending[-1].progress
    assert checkpoint_entries[-1].progress and "A" in checkpoint_entries[-1].inputs


@pytest.mark.asyncio
async def test_focus_probe_only_opens_for_snapshot_with_mention(clock: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    group = FocusGroupRuntime("cooldown")
    monkeypatch.setattr(group, "_ensure_worker", Mock())
    monkeypatch.setattr(group, "_schedule_checkpoint", Mock())
    monkeypatch.setattr(global_config.chat.reply_timing, "delivery_cooldown_initial_seconds", 120)
    chat = _chat(monkeypatch, "A")
    chat._focus_group = group
    group.members["A"] = chat
    cooldown = chat.delivery_cooldown
    for _ in range(3):
        cooldown.record_failure()
    await chat.register_message(_message("too-early"))
    clock.return_value += 60
    assert not group._take_pending_inputs()
    assert cooldown.blocked
    await chat.register_message(_message("probe"))
    assert cooldown.blocked
    assert group._take_pending_inputs()
    assert not cooldown.blocked
    assert cooldown.take_probe()
    await chat.register_message(_message("duplicate"))
    assert not group._take_pending_inputs()
    assert cooldown.blocked and not group.entries[-1].progress
