"""Atomic SQLite capital reservation ledger and risk-based lot sizing."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Optional

from app.broker.client import round_to_tick
from app.config import Config, LotSizingResult, calculate_lot_size
from app.db import Database, utc_now_iso
from app.parser.signal_parser import compute_max_buy_limit, validate_entry_ltp


@dataclass(frozen=True, slots=True)
class ReservationResult:
    """Outcome of an atomic capital reservation & sizing attempt."""

    approved: bool
    reason: str
    reservation_id: Optional[int] = None
    sizing: Optional[LotSizingResult] = None
    max_buy_limit: float = 0.0
    available_capital: float = 0.0


class CapitalGuard:
    """Manages risk-based sizing and persistent SQLite capital_reservations."""

    def __init__(self, config: Config, db: Database) -> None:
        self.config = config
        self.db = db

    def compute_entry_ceiling(
        self, entry_high: float, tick_size: float = 0.05
    ) -> float:
        """Compute max_buy_limit rounded to tick_size."""
        raw_limit = compute_max_buy_limit(
            entry_high=entry_high,
            grace_points=self.config.grace_points,
            max_chase_pct=self.config.max_chase_pct,
        )
        return round_to_tick(raw_limit, tick_size)

    def check_ltp_bounds(
        self, ltp: float, entry_low: float, max_buy_limit: float
    ) -> tuple[bool, str]:
        """Validate LTP >= 0.80 * entry_low and LTP <= max_buy_limit."""
        return validate_entry_ltp(ltp=ltp, entry_low=entry_low, max_buy_limit=max_buy_limit)

    async def size_and_reserve(
        self,
        *,
        symbol: str,
        entry_low: float,
        entry_high: float,
        channel_sl: float,
        ltp: float,
        lot_size: int,
        tick_size: float,
        broker_free_cash: float,
        trade_id: Optional[int] = None,
    ) -> ReservationResult:
        """Atomically compute lot size and reserve required capital in SQLite."""
        max_buy_limit = self.compute_entry_ceiling(entry_high, tick_size=tick_size)
        ltp_ok, ltp_reason = self.check_ltp_bounds(ltp, entry_low, max_buy_limit)
        if not ltp_ok:
            return ReservationResult(
                approved=False,
                reason=ltp_reason,
                max_buy_limit=max_buy_limit,
            )

        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> ReservationResult:
            row_res = conn.execute(
                "SELECT COALESCE(SUM(amount), 0.0) AS total_res "
                "FROM capital_reservations WHERE status = 'RESERVED'"
            ).fetchone()
            existing_reserved = float(row_res["total_res"]) if row_res else 0.0

            row_dep = conn.execute(
                "SELECT COALESCE(SUM(qty * entry_price), 0.0) AS deployed "
                "FROM positions WHERE status IN ('OPEN', 'EXIT_PENDING')"
            ).fetchone()
            deployed_capital = float(row_dep["deployed"]) if row_dep else 0.0

            remaining_bot_cap = max(0.0, self.config.total_capital - deployed_capital)
            cap_ceiling = min(
                remaining_bot_cap,
                max(0.0, broker_free_cash),
                self.config.max_capital_per_trade,
            )
            available_capital = max(0.0, cap_ceiling - existing_reserved)

            sizing = calculate_lot_size(
                max_risk_per_trade=self.config.max_risk_per_trade,
                available_capital=available_capital,
                max_lots_per_trade=self.config.max_lots_per_trade,
                entry_high=entry_high,
                channel_sl=channel_sl,
                entry_slippage_buffer=self.config.entry_slippage_buffer,
                lot_size=lot_size,
                buy_limit_price=max_buy_limit,
            )

            if sizing.lots <= 0 or sizing.capital_required > available_capital:
                return ReservationResult(
                    approved=False,
                    reason=sizing.reason,
                    sizing=sizing,
                    max_buy_limit=max_buy_limit,
                    available_capital=round(available_capital, 2),
                )

            cur = conn.execute(
                """
                INSERT INTO capital_reservations (trade_id, symbol, amount, status, created_at)
                VALUES (?, ?, ?, 'RESERVED', ?)
                """,
                (trade_id, symbol, sizing.capital_required, now),
            )
            return ReservationResult(
                approved=True,
                reason="OK",
                reservation_id=int(cur.lastrowid),
                sizing=sizing,
                max_buy_limit=max_buy_limit,
                available_capital=round(available_capital, 2),
            )

        return await self.db.execute_write(_tx)

    async def attach_trade_id(self, reservation_id: int, trade_id: int) -> None:
        """Link a capital reservation to its created trade_id."""

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE capital_reservations SET trade_id = ? WHERE id = ?",
                (trade_id, reservation_id),
            )

        await self.db.execute_write(_tx)

    async def release_reservation(self, reservation_id: int) -> None:
        """Release a single capital reservation after confirmed cancel/reject."""
        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE capital_reservations
                SET status = 'RELEASED', released_at = ?
                WHERE id = ? AND status = 'RESERVED'
                """,
                (now, reservation_id),
            )

        await self.db.execute_write(_tx)

    async def consume_reservation(self, reservation_id: int) -> None:
        """Mark reservation as CONSUMED once entry order is filled into an open position."""
        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE capital_reservations
                SET status = 'CONSUMED', released_at = ?
                WHERE id = ? AND status = 'RESERVED'
                """,
                (now, reservation_id),
            )

        await self.db.execute_write(_tx)

    def get_total_reserved(self) -> float:
        """Read current total RESERVED capital."""
        row = self.db.fetch_one(
            "SELECT COALESCE(SUM(amount), 0.0) AS total_res "
            "FROM capital_reservations WHERE status = 'RESERVED'"
        )
        return float(row["total_res"]) if row else 0.0
