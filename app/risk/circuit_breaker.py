"""Persistent SAFE_MODE circuit breaker for flattrade_bot."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Optional

from app.broker.client import FlattradeClient
from app.config import Config
from app.db import Database

logger = logging.getLogger(__name__)

SAFE_MODE_KEY = "SAFE_MODE"
SAFE_MODE_REASON_KEY = "SAFE_MODE_REASON"


class CircuitBreaker:
    """Triggers and persists SAFE_MODE in SQLite system_state across restarts."""

    def __init__(
        self,
        config: Config,
        db: Database,
        *,
        alert_fn: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.alert_fn = alert_fn

    def is_safe_mode(self) -> bool:
        """Return True if SAFE_MODE is currently persisted as active."""
        val = self.db.get_system_state(SAFE_MODE_KEY, "false")
        return str(val).strip().lower() == "true"

    def get_reason(self) -> str:
        return self.db.get_system_state(SAFE_MODE_REASON_KEY, "") or ""

    async def trip(
        self,
        reason: str,
        *,
        event_type: str = "SAFE_MODE_TRIPPED",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """Activate persistent SAFE_MODE (blocks new entries, keeps exits active)."""
        await self.db.set_system_state(SAFE_MODE_KEY, "true")
        await self.db.set_system_state(SAFE_MODE_REASON_KEY, reason)
        await self.db.log_event(event_type, "CRITICAL", reason, details)
        logger.critical("SAFE_MODE tripped: %s", reason)
        if self.alert_fn is not None:
            try:
                await self.alert_fn(f"[SAFE_MODE] {reason}")
            except Exception as exc:
                logger.warning("CircuitBreaker alert failed: %s", exc)

    async def authorize_recovery(
        self,
        *,
        reconciliation_ok: bool,
        operator: str = "ADMIN",
    ) -> tuple[bool, str]:
        """Clear SAFE_MODE only after reconciliation succeeds and operator authorizes."""
        if not reconciliation_ok:
            return False, "Cannot clear SAFE_MODE: reconciliation has not passed."
        await self.db.set_system_state(SAFE_MODE_KEY, "false")
        await self.db.set_system_state(SAFE_MODE_REASON_KEY, "")
        await self.db.log_event(
            "SAFE_MODE_CLEARED",
            "WARNING",
            f"SAFE_MODE manually cleared by {operator} after reconciliation",
        )
        return True, "SAFE_MODE cleared."

    async def check_daily_loss(
        self,
        *,
        realized_pnl: float,
        unrealized_pnl: float,
        charges: float,
    ) -> bool:
        """Trip SAFE_MODE if net daily P&L breaches -MAX_DAILY_LOSS."""
        net_total = realized_pnl + unrealized_pnl - charges
        if net_total <= -self.config.max_daily_loss:
            await self.trip(
                f"Daily loss limit reached: net_pnl={net_total:.2f} <= -{self.config.max_daily_loss:.2f}",
                event_type="DAILY_LOSS_LIMIT",
                details={
                    "realized_pnl": realized_pnl,
                    "unrealized_pnl": unrealized_pnl,
                    "charges": charges,
                    "net_total": net_total,
                },
            )
            return True
        return False

    async def check_ws_health(self, client: FlattradeClient) -> bool:
        """Trip SAFE_MODE if WebSocket market data is stale."""
        if client.is_ws_stale(self.config.websocket_stale_sec):
            await self.trip(
                f"Stale WebSocket data (> {self.config.websocket_stale_sec}s)",
                event_type="WEBSOCKET_STALE",
            )
            return True
        return False
