"""Centralized pre-trade gatekeeper for all BUY entry signals."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.broker.client import FlattradeClient
from app.config import Config
from app.db import Database, utc_now_iso
from app.parser.signal_parser import ParsedSignal, SignalAction
from app.risk.circuit_breaker import CircuitBreaker

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Result of RiskManager.approve_entry()."""

    approved: bool
    reason: str


class RiskManager:
    """Validates every incoming BUY signal against session, risk, and safety gates."""

    def __init__(
        self,
        config: Config,
        db: Database,
        circuit_breaker: CircuitBreaker,
        client: Optional[FlattradeClient] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.circuit_breaker = circuit_breaker
        self.client = client

    async def approve_entry(
        self,
        *,
        signal: ParsedSignal,
        symbol: str,
        msg_id: int,
        channel_id: int,
        raw_text: str,
        signal_ts: datetime,
        now_utc: Optional[datetime] = None,
        is_expiry_day: bool = False,
        reconciliation_ok: bool = True,
        require_fresh_ws: bool = True,
        realized_pnl_today: float = 0.0,
        unrealized_pnl: float = 0.0,
        charges_today: float = 0.0,
    ) -> RiskDecision:
        """Run all pre-trade checks and log decision to signals and bot_events."""
        current_utc = now_utc or datetime.now(timezone.utc)
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.replace(tzinfo=timezone.utc)
        current_ist = current_utc.astimezone(IST)
        today_str = current_ist.date().isoformat()

        decision = await self._evaluate(
            signal=signal,
            symbol=symbol,
            signal_ts=signal_ts,
            current_utc=current_utc,
            current_ist=current_ist,
            today_str=today_str,
            is_expiry_day=is_expiry_day,
            reconciliation_ok=reconciliation_ok,
            require_fresh_ws=require_fresh_ws,
            realized_pnl_today=realized_pnl_today,
            unrealized_pnl=unrealized_pnl,
            charges_today=charges_today,
        )

        await self._log_decision(
            signal=signal,
            msg_id=msg_id,
            channel_id=channel_id,
            raw_text=raw_text,
            signal_ts=signal_ts,
            decision=decision,
        )
        return decision

    async def _evaluate(
        self,
        *,
        signal: ParsedSignal,
        symbol: str,
        signal_ts: datetime,
        current_utc: datetime,
        current_ist: datetime,
        today_str: str,
        is_expiry_day: bool,
        reconciliation_ok: bool,
        require_fresh_ws: bool,
        realized_pnl_today: float,
        unrealized_pnl: float,
        charges_today: float,
    ) -> RiskDecision:
        if signal.action != SignalAction.BUY:
            return RiskDecision(False, f"Signal action is {signal.action.value}, not BUY")

        if self.circuit_breaker.is_safe_mode():
            return RiskDecision(
                False,
                f"SAFE_MODE active: {self.circuit_breaker.get_reason() or 'manual recovery required'}",
            )

        if not reconciliation_ok:
            return RiskDecision(False, "Reconciliation not healthy")

        trading_enabled = self.db.get_system_state("TRADING_ENABLED", "true")
        if str(trading_enabled).strip().lower() != "true":
            return RiskDecision(False, "Trading is disabled/paused")

        no_trade_date = self.db.get_system_state("NO_TRADE_DATE", "")
        if no_trade_date == today_str:
            return RiskDecision(False, f"NO_TRADE_TODAY active for {today_str}")

        if signal.index_name == "SENSEX" and not self.config.allow_bfo:
            return RiskDecision(False, "SENSEX (BFO) blocked by ALLOW_BFO=False")

        # Weekend / NSE holiday check
        if current_ist.date().weekday() >= 5 or self.config.is_nse_holiday(current_ist.date()):
            return RiskDecision(False, f"Non-trading day ({today_str})")

        # Session time rules
        now_t = current_ist.time().replace(tzinfo=None)
        if now_t > self.config.last_entry_time:
            return RiskDecision(
                False,
                f"Past LAST_ENTRY_TIME ({self.config.last_entry_time.strftime('%H:%M')} IST)",
            )
        if is_expiry_day and now_t > self.config.skip_expiry_after:
            return RiskDecision(
                False,
                f"Same-day expiry entry blocked after {self.config.skip_expiry_after.strftime('%H:%M')} IST",
            )

        # Signal age check
        age_sec = (current_utc - signal_ts).total_seconds()
        if age_sec > self.config.max_signal_age_sec:
            return RiskDecision(
                False,
                f"Signal too old ({age_sec:.1f}s > {self.config.max_signal_age_sec}s)",
            )

        # Daily loss limit check
        if await self.circuit_breaker.check_daily_loss(
            realized_pnl=realized_pnl_today,
            unrealized_pnl=unrealized_pnl,
            charges=charges_today,
        ):
            return RiskDecision(False, "Daily loss limit reached; SAFE_MODE tripped")

        # Max trades per day
        row_trades = self.db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM trades WHERE substr(opened_at, 1, 10) = ?",
            (today_str,),
        )
        trades_today = int(row_trades["cnt"]) if row_trades else 0
        if trades_today >= self.config.max_trades_per_day:
            return RiskDecision(
                False,
                f"MAX_TRADES_PER_DAY reached ({trades_today}/{self.config.max_trades_per_day})",
            )

        # Max open positions
        row_pos = self.db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM positions WHERE status IN ('PENDING_ENTRY', 'OPEN', 'EXIT_PENDING', 'PARTIALLY_EXITED')"
        )
        open_positions = int(row_pos["cnt"]) if row_pos else 0
        if open_positions >= self.config.max_open_positions:
            return RiskDecision(
                False,
                f"MAX_OPEN_POSITIONS reached ({open_positions}/{self.config.max_open_positions})",
            )

        # Overlapping symbol lock
        existing_sym = self.db.fetch_one(
            "SELECT status FROM positions WHERE symbol = ? AND status IN ('PENDING_ENTRY', 'OPEN', 'EXIT_PENDING', 'PARTIALLY_EXITED')",
            (symbol,),
        )
        if existing_sym is not None:
            return RiskDecision(
                False,
                f"Overlapping symbol lock: {symbol} already {existing_sym['status']}",
            )

        # Fresh WebSocket LTP check
        if require_fresh_ws and self.client is not None:
            if self.client.is_ws_stale(self.config.websocket_stale_sec):
                return RiskDecision(False, "WebSocket market data is stale")

        return RiskDecision(True, "APPROVED")

    async def _log_decision(
        self,
        *,
        signal: ParsedSignal,
        msg_id: int,
        channel_id: int,
        raw_text: str,
        signal_ts: datetime,
        decision: RiskDecision,
    ) -> None:
        now = utc_now_iso()
        sig_ts_iso = signal_ts.isoformat()

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO signals (
                    msg_id, channel_id, raw_text, action, index_name, option_type,
                    strike, entry_low, entry_high, stop_loss, target, product,
                    reason, reply_to_msg_id, is_edited, signal_ts, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    msg_id,
                    channel_id,
                    raw_text,
                    signal.action.value,
                    signal.index_name,
                    signal.option_type,
                    signal.strike,
                    signal.entry_low,
                    signal.entry_high,
                    signal.stop_loss,
                    signal.target,
                    signal.product.value,
                    decision.reason,
                    signal.reply_to_msg_id,
                    sig_ts_iso,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO bot_events (event_type, severity, message, details_json, created_at)
                VALUES (?, ?, ?, NULL, ?)
                """,
                (
                    "SIGNAL_APPROVED" if decision.approved else "SIGNAL_REJECTED",
                    "INFO" if decision.approved else "WARNING",
                    f"msg_id={msg_id} {signal.index_name} {signal.option_type} {signal.strike}: {decision.reason}",
                    now,
                ),
            )

        await self.db.execute_write(_tx)
