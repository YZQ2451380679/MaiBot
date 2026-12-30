"""每个聊天运行时独立的投递退避。到期只恢复资格，不创建重试任务。"""

from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Literal, Optional

from src.config.config import global_config
from src.platform_io import DeliveryBatch, DeliveryStatus

if TYPE_CHECKING:
    from src.maisaka.runtime import MaisakaHeartFlowChatting

FAILURE_EXPIRY_SECONDS = 3600
PROBE_MIN_SECONDS = 120


def counts_as_failure(batch: DeliveryBatch) -> bool:
    """只统计实际尝试且没有路由送达的失败。主动发送受限仍允许被动回复。"""
    if batch.has_success or any(receipt.metadata.get("partial_delivery") for receipt in batch.receipts):
        return False
    reasons = [
        receipt.metadata.get("failure_reason")
        for receipt in batch.receipts
        if receipt.status == DeliveryStatus.FAILED and receipt.metadata.get("delivery_attempted") is not False
    ]
    return bool(reasons) and "proactive_send_not_allowed" not in reasons


@dataclass
class DeliveryCooldown:
    failures: int = 0
    delay: int = 0
    last_failure: float = 0.0
    _probe: Literal["available", "ready", "used"] = "available"

    def reset(self) -> None:
        self.failures = self.delay = 0
        self.last_failure = 0.0
        self._probe = "available"

    @property
    def active(self) -> bool:
        """试探只给当前回复一次机会，不解除定时唤醒限制。"""
        return self.delay > 0 and monotonic() - self.last_failure < self.delay

    def record_failure(self) -> bool:
        """首次达到阈值才冷却。到期后的下一次失败直接增加退避，不重算阈值。"""
        timing = global_config.chat.reply_timing
        now = monotonic()
        elapsed = now - self.last_failure
        if elapsed < self.delay:
            return True
        if elapsed >= FAILURE_EXPIRY_SECONDS:
            self.reset()
        self.last_failure = now
        self.failures += 1
        if not self.delay and self.failures < timing.delivery_failure_threshold:
            return False
        self.delay = min(
            self.delay * 2 if self.delay else timing.delivery_cooldown_initial_seconds,
            timing.delivery_cooldown_max_seconds,
        )
        self._probe = "available"
        return True

    @property
    def can_probe(self) -> bool:
        """长冷却的后半段只允许一条新 @ 触发试探，不延长原截止时间。"""
        return (
            self._probe == "available"
            and self.delay >= PROBE_MIN_SECONDS
            and self.delay / 2 <= monotonic() - self.last_failure < self.delay
        )

    def offer_probe(self) -> bool:
        if not self.can_probe:
            return False
        self._probe = "ready"
        return True

    def take_probe(self) -> bool:
        if self._probe != "ready":
            return False
        self._probe = "used"
        return self.active

    @property
    def blocked(self) -> bool:
        return self.active and self._probe != "ready"


def cooldown_for(runtime: "MaisakaHeartFlowChatting") -> Optional[DeliveryCooldown]:
    if not global_config.chat.reply_timing.delivery_cooldown_enabled:
        return None
    return runtime.delivery_cooldown


def delivery_blocked(runtime: "MaisakaHeartFlowChatting", *, message_id: Optional[str] = None) -> bool:
    cooldown = cooldown_for(runtime)
    return cooldown is not None and (
        cooldown.blocked or (message_id is not None and message_id == runtime._cooling_message_id)
    )
