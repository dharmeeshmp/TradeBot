"""Startup, post-reconnect, and periodic reconciliation engine (TG_-isolated)."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from app.broker.client import FlattradeClient, TokenError
from app.config import Config
from app.db import Database, utc_now_iso

logger = logging.getLogger(__name__)

BOT_REMARKS_PREFIX = "TG_"
ACTIVE_LOCAL_ORDER_STATUSES = (
    "CREATED",
    "SUBMITTED",
    "ACKNOWLEDGED",
    "PARTIALLY_FILLED",
    "CANCEL_PENDING",
    "UNKNOWN",
    "OPEN",
    "TRIGGER_PENDING",
)
BROKER_OPEN_STATUSES = frozenset({"OPEN", "TRIGGER_PENDING", "PENDING", "PARTIALLY_FILLED"})
BROKER_TERMINAL_FAIL_STATUSES = frozenset({"CANCELED", "CANCELLED", "REJECTED"})


def _normalize_broker_status(raw_status: str) -> str:
    s = raw_status.strip().upper()
    if s == "CANCELED":
        return "CANCELLED"
    if s == "COMPLETE":
        return "FILLED"
    return s


def _is_tg_order(broker_order: dict[str, Any], order_remarks: str) -> bool:
    remarks = str(broker_order.get("remarks") or "").strip()
    return remarks == order_remarks or remarks.startswith(BOT_REMARKS_PREFIX)


@dataclass(slots=True)
class ReconciliationResult:
    """Outcome of a reconciliation pass."""

    ok: bool
    safe_mode: bool
    resolved_unknown_orders: int = 0
    cancelled_orphaned_sl: int = 0
    manual_exits_detected: int = 0
    mismatches: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class ReconciliationEngine:
    """Reconciles local SQLite state with Flattrade REST state for TG_ orders only."""

    def __init__(
        self,
        config: Config,
        db: Database,
        client: FlattradeClient,
        *,
        alert_fn: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.client = client
        self.alert_fn = alert_fn

    async def _send_alert(self, message: str) -> None:
        if self.alert_fn is not None:
            try:
                await self.alert_fn(message)
            except Exception as exc:
                logger.warning("Reconciliation alert callback failed: %s", exc)

    async def reconcile(self, *, trigger: str = "STARTUP") -> ReconciliationResult:
        """Run full TG_-isolated reconciliation. Enters SAFE_MODE on any unresolved mismatch."""
        result = ReconciliationResult(ok=True, safe_mode=False)

        try:
            order_book = await self.client.get_order_book()
            broker_positions = await self.client.get_positions()
        except TokenError as exc:
            return await self._enter_safe_mode(
                result, f"[{trigger}] Invalid/stale session token: {exc}"
            )
        except Exception as exc:
            return await self._enter_safe_mode(
                result, f"[{trigger}] Broker API failure during reconciliation: {exc}"
            )

        # Strictly filter broker order book to TG_-owned orders (ignore ALGO_ etc.)
        tg_broker_orders = [
            o for o in order_book if _is_tg_order(o, self.config.order_remarks)
        ]
        broker_orders_by_id: dict[str, dict[str, Any]] = {
            str(o.get("norenordno")): o
            for o in tg_broker_orders
            if o.get("norenordno")
        }

        # 1 & 2. Reconcile local active/UNKNOWN orders against TG_ broker order book
        await self._reconcile_orders(broker_orders_by_id, result)

        # 3 & 4. Reconcile derived bot positions & clean up orphaned SL-LMT orders
        await self._reconcile_positions_and_orphaned_sl(
            broker_positions=broker_positions,
            tg_broker_orders=tg_broker_orders,
            result=result,
        )

        # 5. Detect any open TG_ orders on broker not tracked in local DB
        local_broker_ids = {
            str(row["broker_order_id"])
            for row in self.db.fetch_all(
                "SELECT broker_order_id FROM orders WHERE broker_order_id IS NOT NULL"
            )
        }
        for ord_id, b_ord in broker_orders_by_id.items():
            b_status = str(b_ord.get("status") or "").strip().upper()
            if b_status in BROKER_OPEN_STATUSES and ord_id not in local_broker_ids:
                result.mismatches.append(
                    f"Untracked open TG_ broker order {ord_id} ({b_ord.get('tsym')})"
                )

        if result.mismatches:
            return await self._enter_safe_mode(
                result,
                f"[{trigger}] Reconciliation mismatches: " + "; ".join(result.mismatches),
            )

        await self.db.log_event(
            "RECONCILIATION_OK",
            "INFO",
            f"Reconciliation passed ({trigger})",
            {
                "resolved_unknown_orders": result.resolved_unknown_orders,
                "cancelled_orphaned_sl": result.cancelled_orphaned_sl,
                "manual_exits_detected": result.manual_exits_detected,
                "notes": result.notes,
            },
        )
        return result

    async def _enter_safe_mode(
        self, result: ReconciliationResult, reason: str
    ) -> ReconciliationResult:
        result.ok = False
        result.safe_mode = True
        if reason not in result.mismatches:
            result.mismatches.append(reason)

        await self.db.set_system_state("SAFE_MODE", "true")
        await self.db.log_event(
            "RECONCILIATION_MISMATCH",
            "CRITICAL",
            reason,
            {"mismatches": result.mismatches},
        )
        await self._send_alert(f"[SAFE_MODE] {reason}")
        return result

    async def _reconcile_orders(
        self,
        broker_orders_by_id: dict[str, dict[str, Any]],
        result: ReconciliationResult,
    ) -> None:
        placeholders = ",".join("?" for _ in ACTIVE_LOCAL_ORDER_STATUSES)
        local_orders = self.db.fetch_all(
            f"SELECT * FROM orders WHERE status IN ({placeholders})",
            ACTIVE_LOCAL_ORDER_STATUSES,
        )

        for row in local_orders:
            local_id = int(row["id"])
            local_status = str(row["status"]).upper()
            broker_order_id = row["broker_order_id"]
            trade_id = row["trade_id"]

            b_ord = (
                broker_orders_by_id.get(str(broker_order_id))
                if broker_order_id
                else None
            )

            if local_status == "UNKNOWN":
                if b_ord is not None:
                    norm_status = _normalize_broker_status(str(b_ord.get("status", "")))
                    filled_qty = int(float(b_ord.get("fillshares") or 0))
                    avg_prc = float(b_ord.get("avgprc") or 0.0)
                    now = utc_now_iso()

                    def _sync_found(conn: sqlite3.Connection) -> None:
                        conn.execute(
                            """
                            UPDATE orders
                            SET status = ?, filled_qty = ?, avg_fill_price = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (norm_status, filled_qty, avg_prc, now, local_id),
                        )
                        if norm_status in ("CANCELLED", "REJECTED") and trade_id is not None:
                            conn.execute(
                                """
                                UPDATE capital_reservations
                                SET status = 'RELEASED', released_at = ?
                                WHERE trade_id = ? AND status = 'RESERVED'
                                """,
                                (now, trade_id),
                            )

                    await self.db.execute_write(_sync_found)
                    result.resolved_unknown_orders += 1
                    result.notes.append(
                        f"Resolved UNKNOWN order {broker_order_id} -> {norm_status}"
                    )
                else:
                    now = utc_now_iso()

                    def _mark_not_submitted(conn: sqlite3.Connection) -> None:
                        conn.execute(
                            """
                            UPDATE orders
                            SET status = 'FAILED_NOT_SUBMITTED', updated_at = ?
                            WHERE id = ?
                            """,
                            (now, local_id),
                        )
                        if trade_id is not None:
                            conn.execute(
                                """
                                UPDATE capital_reservations
                                SET status = 'RELEASED', released_at = ?
                                WHERE trade_id = ? AND status = 'RESERVED'
                                """,
                                (now, trade_id),
                            )

                    await self.db.execute_write(_mark_not_submitted)
                    result.resolved_unknown_orders += 1
                    result.notes.append(
                        f"UNKNOWN order id={local_id} absent on broker -> FAILED_NOT_SUBMITTED & reservation released"
                    )
                continue

            # Non-UNKNOWN active local order
            if b_ord is not None:
                norm_status = _normalize_broker_status(str(b_ord.get("status", "")))
                filled_qty = int(float(b_ord.get("fillshares") or 0))
                avg_prc = float(b_ord.get("avgprc") or 0.0)
                if norm_status != local_status or filled_qty != int(row["filled_qty"]):
                    now = utc_now_iso()

                    def _update_ord(conn: sqlite3.Connection) -> None:
                        conn.execute(
                            """
                            UPDATE orders
                            SET status = ?, filled_qty = ?, avg_fill_price = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (norm_status, filled_qty, avg_prc, now, local_id),
                        )

                    await self.db.execute_write(_update_ord)
                    result.notes.append(
                        f"Synced order {broker_order_id}: {local_status} -> {norm_status}"
                    )

    async def _reconcile_positions_and_orphaned_sl(
        self,
        *,
        broker_positions: list[dict[str, Any]],
        tg_broker_orders: list[dict[str, Any]],
        result: ReconciliationResult,
    ) -> None:
        # Map broker netqty by tsym (read-only lookup; we ONLY inspect symbols owned in tradebot.db)
        broker_netqty_by_sym: dict[str, int] = {}
        for pos in broker_positions:
            tsym = str(pos.get("tsym") or "").strip()
            if not tsym:
                continue
            try:
                netqty = int(float(pos.get("netqty") or 0))
            except (TypeError, ValueError):
                netqty = 0
            broker_netqty_by_sym[tsym] = broker_netqty_by_sym.get(tsym, 0) + netqty

        local_positions = self.db.fetch_all(
            "SELECT * FROM positions WHERE status IN ('OPEN', 'EXIT_PENDING')"
        )

        for pos_row in local_positions:
            symbol = str(pos_row["symbol"])
            trade_id = int(pos_row["trade_id"])
            local_qty = int(pos_row["qty"])
            sl_order_id = pos_row["sl_order_id"]

            broker_qty = broker_netqty_by_sym.get(symbol, 0)

            if broker_qty == 0 and local_qty > 0:
                # Manual broker exit detected! Cancel any orphaned TG_ SL-LMT order.
                orphaned_sl_ids: list[str] = []
                for b_ord in tg_broker_orders:
                    if (
                        str(b_ord.get("tsym") or "") == symbol
                        and str(b_ord.get("prctyp") or "").upper() == "SL-LMT"
                        and str(b_ord.get("status") or "").upper() in BROKER_OPEN_STATUSES
                    ):
                        if b_ord.get("norenordno"):
                            orphaned_sl_ids.append(str(b_ord["norenordno"]))

                if sl_order_id and str(sl_order_id) not in orphaned_sl_ids:
                    # Also check single_order_history or cancel if still active
                    orphaned_sl_ids.append(str(sl_order_id))

                for oid in orphaned_sl_ids:
                    try:
                        await self.client.cancel_order(oid)
                        result.cancelled_orphaned_sl += 1
                    except Exception as exc:
                        result.mismatches.append(
                            f"Failed to cancel orphaned SL order {oid} for {symbol}: {exc}"
                        )

                now = utc_now_iso()

                def _close_manual(conn: sqlite3.Connection) -> None:
                    conn.execute(
                        """
                        UPDATE positions
                        SET status = 'CLOSED', updated_at = ?
                        WHERE symbol = ?
                        """,
                        (now, symbol),
                    )
                    conn.execute(
                        """
                        UPDATE trades
                        SET status = 'CLOSED', closed_at = ?
                        WHERE id = ?
                        """,
                        (now, trade_id),
                    )
                    conn.execute(
                        """
                        UPDATE capital_reservations
                        SET status = 'RELEASED', released_at = ?
                        WHERE trade_id = ? AND status = 'RESERVED'
                        """,
                        (now, trade_id),
                    )

                await self.db.execute_write(_close_manual)
                result.manual_exits_detected += 1
                msg = (
                    f"Manual broker exit detected for {symbol} (trade_id={trade_id}); "
                    f"cancelled {len(orphaned_sl_ids)} orphaned SL-LMT order(s)."
                )
                result.notes.append(msg)
                await self.db.log_event(
                    "MANUAL_BROKER_EXIT",
                    "WARNING",
                    msg,
                    {"symbol": symbol, "trade_id": trade_id, "cancelled_sl": orphaned_sl_ids},
                )
                await self._send_alert(f"[MANUAL EXIT] {msg}")

            elif broker_qty != local_qty:
                result.mismatches.append(
                    f"Position qty mismatch for {symbol}: local={local_qty}, broker={broker_qty}"
                )
