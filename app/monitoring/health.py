"""Runtime health tracker for API, WebSocket freshness, DB queue, and P&L."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from app.broker.client import FlattradeClient
from app.config import Config
from app.db import Database
from app.engine.capital_guard import CapitalGuard
from app.engine.position_manager import PositionManager
from app.risk.circuit_breaker import CircuitBreaker

IST = timezone(timedelta(hours=5, minutes=30))


class HealthMonitor:
    """Aggregates live operational metrics for /health and /status."""

    def __init__(
        self,
        config: Config,
        db: Database,
        client: FlattradeClient,
        capital_guard: CapitalGuard,
        position_manager: PositionManager,
        circuit_breaker: CircuitBreaker,
    ) -> None:
        self.config = config
        self.db = db
        self.client = client
        self.capital_guard = capital_guard
        self.position_manager = position_manager
        self.circuit_breaker = circuit_breaker
        self.ltp_by_symbol: dict[str, float] = {}

    def _read_token_status(self) -> tuple[bool, str]:
        path = self.config.shared_token_path
        if not path.exists():
            return False, "MISSING"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            t_date = str(data.get("trade_date") or "")
            today = datetime.now(IST).date().isoformat()
            return (t_date == today and bool(data.get("token"))), t_date or "UNKNOWN"
        except Exception:
            return False, "UNREADABLE"

    def get_daily_realized_pnl(self) -> float:
        today = datetime.now(IST).date().isoformat()
        row = self.db.fetch_one(
            "SELECT COALESCE(SUM(net_pnl), 0.0) AS total FROM pnl_journal WHERE trade_date = ?",
            (today,),
        )
        return float(row["total"]) if row else 0.0

    def get_unrealized_pnl(self) -> float:
        total = 0.0
        for pos in self.position_manager.list_open_positions():
            ltp = self.ltp_by_symbol.get(pos.symbol, pos.avg_entry_price)
            total += (ltp - pos.avg_entry_price) * pos.filled_qty
        return round(total, 2)

    def get_health_summary(self) -> dict[str, Any]:
        token_valid, token_date = self._read_token_status()
        ws_age: Optional[float] = None
        if self.client.last_ws_heartbeat > 0:
            ws_age = round(time.monotonic() - self.client.last_ws_heartbeat, 1)

        writer_task = self.db._writer_task
        db_writer_alive = writer_task is not None and not writer_task.done()
        db_queue_depth = self.db._queue.qsize() if self.db._queue is not None else 0

        pending_row = self.db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM orders WHERE status IN ('CREATED','SUBMITTED','ACKNOWLEDGED','CANCEL_PENDING','UNKNOWN','TRIGGER_PENDING')"
        )
        pending_orders = int(pending_row["cnt"]) if pending_row else 0
        open_positions = len(self.position_manager.list_open_positions())

        reserved = self.capital_guard.get_total_reserved()
        deployed = sum(
            p.qty_times_entry if hasattr(p, "qty_times_entry") else (p.filled_qty * p.avg_entry_price)
            for p in self.position_manager.list_open_positions()
        )
        available = max(0.0, self.config.total_capital - deployed - reserved)

        return {
            "paper_trade": self.config.paper_trade,
            "api_token_valid": token_valid,
            "token_trade_date": token_date,
            "ws_connected": self.client.ws_connected,
            "last_tick_age_sec": ws_age,
            "db_writer_alive": db_writer_alive,
            "db_queue_depth": db_queue_depth,
            "pending_orders": pending_orders,
            "open_positions": open_positions,
            "total_capital": round(self.config.total_capital, 2),
            "reserved_capital": round(reserved, 2),
            "available_capital": round(available, 2),
            "realized_pnl_today": round(self.get_daily_realized_pnl(), 2),
            "unrealized_pnl": self.get_unrealized_pnl(),
            "safe_mode": self.circuit_breaker.is_safe_mode(),
            "safe_mode_reason": self.circuit_breaker.get_reason(),
            "trading_enabled": self.db.get_system_state("TRADING_ENABLED", "true") == "true",
        }

    def format_health_text(self) -> str:
        s = self.get_health_summary()
        ws_age = f"{s['last_tick_age_sec']}s" if s["last_tick_age_sec"] is not None else "N/A"
        return (
            f"*System Health*\n"
            f"Mode: `{'PAPER' if s['paper_trade'] else 'LIVE'}` | "
            f"Trading: `{'ON' if s['trading_enabled'] else 'OFF'}` | "
            f"SAFE_MODE: `{'ON' if s['safe_mode'] else 'OFF'}`\n"
            f"Token: `{'VALID' if s['api_token_valid'] else 'INVALID'}` (`{s['token_trade_date']}`)\n"
            f"WebSocket: `{'CONNECTED' if s['ws_connected'] else 'DISCONNECTED'}` (Age: `{ws_age}`)\n"
            f"DB Writer: `{'ALIVE' if s['db_writer_alive'] else 'DEAD'}` (Queue: `{s['db_queue_depth']}`)\n"
            f"Orders Pending: `{s['pending_orders']}` | Open Positions: `{s['open_positions']}`\n"
            f"Capital Avail/Res: `Rs {s['available_capital']:,.2f}` / `Rs {s['reserved_capital']:,.2f}`\n"
            f"P&L (Realized / MTM): `Rs {s['realized_pnl_today']:,.2f}` / `Rs {s['unrealized_pnl']:,.2f}`"
        )
