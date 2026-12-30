"""每个聊天运行时独立的投递退避。到期只恢复资格，不创建重试任务。"""

from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Optional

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
    probe_used: bool = False
    probe_pending: bool = False

    def reset(self) -> None:
        self.failures = self.delay = 0
        self.last_failure = 0.0
        self.probe_used = self.probe_pending = False

    def _elapsed(self) -> float:
        elapsed = monotonic() - self.last_failure
        if self.failures and elapsed >= FAILURE_EXPIRY_SECONDS:
            self.reset()
        if elapsed >= self.delay:
            self.probe_pending = False
        return elapsed

    def record_failure(self) -> bool:
        """首次达到阈值才冷却。到期后的下一次失败直接增加退避，不重算阈值。"""
        timing = global_config.chat.reply_timing
        elapsed = self._elapsed()
        if elapsed < self.delay:
            return True
        self.last_failure = monotonic()
        self.failures += 1
        if not self.delay and self.failures < timing.delivery_failure_threshold:
            return False
        self.delay = min(
            self.delay * 2 if self.delay else timing.delivery_cooldown_initial_seconds,
            timing.delivery_cooldown_max_seconds,
        )
        self.probe_used = self.probe_pending = False
        return True

    def offer_probe(self) -> None:
        """长冷却的后半段只允许一条新 @ 触发试探，不延长原截止时间。"""
        elapsed = self._elapsed()
        if self.delay >= PROBE_MIN_SECONDS and self.delay / 2 <= elapsed < self.delay and not self.probe_used:
            self.probe_used = self.probe_pending = True

    def take_probe(self) -> bool:
        pending = self.probe_pending
        self.probe_pending = False
        return pending

    @property
    def blocked(self) -> bool:
        return self._elapsed() < self.delay and not self.probe_pending


def cooldown_for(runtime: "MaisakaHeartFlowChatting") -> Optional[DeliveryCooldown]:
    if not global_config.chat.reply_timing.delivery_cooldown_enabled:
        return None
    return runtime.delivery_cooldown


def delivery_blocked(runtime: "MaisakaHeartFlowChatting") -> bool:
    cooldown = cooldown_for(runtime)
    return cooldown is not None and cooldown.blocked
