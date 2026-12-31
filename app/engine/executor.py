"""Order state machine with idempotency, UNKNOWN recovery, and unfilled timeout."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from app.broker.api_helper import FlattradeApiError
from app.broker.client import ALLOWED_ORDER_TYPES, BrokerError, FlattradeClient, map_product_code
from app.config import Config
from app.db import Database, utc_now_iso
from app.engine.capital_guard import CapitalGuard
from app.parser.signal_parser import ProductType

logger = logging.getLogger(__name__)


def _map_broker_status(raw: str, filled_qty: int, ordered_qty: int) -> str:
    s = raw.strip().upper()
    if s in {"COMPLETE", "FILLED"}:
        if 0 < filled_qty < ordered_qty:
            return "PARTIALLY_FILLED"
        return "FILLED"
    if s in {"CANCELED", "CANCELLED"}:
        return "PARTIALLY_FILLED" if filled_qty > 0 else "CANCELLED"
    if s == "REJECTED":
        return "REJECTED"
    if s in {"OPEN", "TRIGGER_PENDING", "PENDING", "VALIDATION PENDING"}:
        return "PARTIALLY_FILLED" if filled_qty > 0 else "ACKNOWLEDGED"
    return "ACKNOWLEDGED"


@dataclass(frozen=True, slots=True)
class OrderResult:
    """Finalized outcome of an order submission + monitoring cycle."""

    order_id: int
    idempotency_key: str
    broker_order_id: Optional[str]
    status: str
    ordered_qty: int
    filled_qty: int
    avg_fill_price: float
    reject_reason: Optional[str] = None


class OrderExecutor:
    """Manages order lifecycle: CREATED -> SUBMITTED -> ACKNOWLEDGED -> terminal states."""

    def __init__(
        self,
        config: Config,
        db: Database,
        client: FlattradeClient,
        capital_guard: Optional[CapitalGuard] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.client = client
        self.capital_guard = capital_guard

    async def submit_and_monitor_entry(
        self,
        *,
        trade_id: int,
        exchange: str,
        tsym: str,
        qty: int,
        price: float,
        product: ProductType | str,
        tick_size: float = 0.05,
        reservation_id: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        poll_interval_sec: float = 0.5,
        timeout_sec: Optional[float] = None,
    ) -> OrderResult:
        """Submit a BUY LMT entry order, monitor until fill or timeout-cancel."""
        idem_key = idempotency_key or f"ENTRY-{trade_id}-{uuid.uuid4().hex[:8]}"
        prd = map_product_code(product, exchange)
        order_id = await self._create_order_record(
            idempotency_key=idem_key,
            trade_id=trade_id,
            symbol=tsym,
            exchange=exchange,
            side="B",
            order_type="LMT",
            product=prd,
            qty=qty,
            price=price,
            trigger_price=0.0,
        )

        broker_order_id, status, reject_reason = await self._submit_to_broker(
            order_id=order_id,
            exchange=exchange,
            tsym=tsym,
            qty=qty,
            side="B",
            order_type="LMT",
            product=prd,
            price=price,
            trigger_price=0.0,
            tick_size=tick_size,
        )

        if status in {"REJECTED", "UNKNOWN"}:
            if status == "REJECTED" and reservation_id is not None and self.capital_guard:
                await self.capital_guard.release_reservation(reservation_id)
            row = self.db.fetch_one("SELECT * FROM orders WHERE id = ?", (order_id,))
            return OrderResult(
                order_id=order_id,
                idempotency_key=idem_key,
                broker_order_id=broker_order_id,
                status=status,
                ordered_qty=qty,
                filled_qty=int(row["filled_qty"]) if row else 0,
                avg_fill_price=float(row["avg_fill_price"]) if row else 0.0,
                reject_reason=reject_reason,
            )

        # Monitor until FILLED, CANCELLED, REJECTED, or UNFILLED_TIMEOUT_SEC
        wait_limit = timeout_sec if timeout_sec is not None else self.config.unfilled_timeout_sec
        deadline = time.monotonic() + wait_limit
        filled_qty = 0
        avg_price = 0.0

        while True:
            hist = await self.client.single_order_history(broker_order_id or "")
            if hist:
                latest = hist[0]
                filled_qty = int(float(latest.get("fillshares") or 0))
                avg_price = float(latest.get("avgprc") or price)
                status = _map_broker_status(
                    str(latest.get("status") or ""), filled_qty, qty
                )
                await self._update_order_status(
                    order_id,
                    status=status,
                    filled_qty=filled_qty,
                    avg_fill_price=avg_price,
                    reject_reason=latest.get("rejreason"),
                )
                if status in {"FILLED", "REJECTED", "CANCELLED"}:
                    break

            if time.monotonic() >= deadline:
                # Unfilled entry timeout -> CANCEL_PENDING -> confirm cancel
                await self._update_order_status(order_id, status="CANCEL_PENDING")
                try:
                    await self.client.cancel_order(broker_order_id or "")
                except Exception as exc:
                    logger.warning("Cancel order %s error: %s", broker_order_id, exc)

                # Confirm terminal state via single_order_history
                for _ in range(10):
                    hist_after = await self.client.single_order_history(broker_order_id or "")
                    if hist_after:
                        latest = hist_after[0]
                        filled_qty = int(float(latest.get("fillshares") or 0))
                        avg_price = float(latest.get("avgprc") or price)
                        status = _map_broker_status(
                            str(latest.get("status") or ""), filled_qty, qty
                        )
                        if status in {"FILLED", "PARTIALLY_FILLED", "CANCELLED", "REJECTED"}:
                            await self._update_order_status(
                                order_id,
                                status=status,
                                filled_qty=filled_qty,
                                avg_fill_price=avg_price,
                            )
                            break
                    await asyncio.sleep(0.2)
                break

            await asyncio.sleep(poll_interval_sec)

        if reservation_id is not None and self.capital_guard is not None:
            if status in {"CANCELLED", "REJECTED"} and filled_qty == 0:
                await self.capital_guard.release_reservation(reservation_id)
            elif filled_qty > 0:
                await self.capital_guard.consume_reservation(reservation_id)

        return OrderResult(
            order_id=order_id,
            idempotency_key=idem_key,
            broker_order_id=broker_order_id,
            status=status,
            ordered_qty=qty,
            filled_qty=filled_qty,
            avg_fill_price=avg_price,
            reject_reason=reject_reason,
        )

    async def place_order_checked(
        self,
        *,
        trade_id: int,
        exchange: str,
        tsym: str,
        qty: int,
        side: str,
        order_type: str,
        product: ProductType | str,
        price: float,
        trigger_price: float = 0.0,
        tick_size: float = 0.05,
        idempotency_key: Optional[str] = None,
    ) -> OrderResult:
        """Submit a LMT or SL-LMT order with idempotency and UNKNOWN handling."""
        prctyp = order_type.strip().upper()
        if prctyp not in ALLOWED_ORDER_TYPES:
            raise BrokerError(f"Disallowed order type: {order_type!r}")

        idem_key = idempotency_key or f"{side}-{trade_id}-{uuid.uuid4().hex[:8]}"
        prd = map_product_code(product, exchange)
        order_id = await self._create_order_record(
            idempotency_key=idem_key,
            trade_id=trade_id,
            symbol=tsym,
            exchange=exchange,
            side="B" if side.upper() in {"B", "BUY"} else "S",
            order_type=prctyp,
            product=prd,
            qty=qty,
            price=price,
            trigger_price=trigger_price,
        )

        broker_order_id, status, reject_reason = await self._submit_to_broker(
            order_id=order_id,
            exchange=exchange,
            tsym=tsym,
            qty=qty,
            side=side,
            order_type=prctyp,
            product=prd,
            price=price,
            trigger_price=trigger_price,
            tick_size=tick_size,
        )
        row = self.db.fetch_one("SELECT * FROM orders WHERE id = ?", (order_id,))
        return OrderResult(
            order_id=order_id,
            idempotency_key=idem_key,
            broker_order_id=broker_order_id,
            status=status,
            ordered_qty=qty,
            filled_qty=int(row["filled_qty"]) if row else 0,
            avg_fill_price=float(row["avg_fill_price"]) if row else 0.0,
            reject_reason=reject_reason,
        )

    async def _create_order_record(
        self,
        *,
        idempotency_key: str,
        trade_id: int,
        symbol: str,
        exchange: str,
        side: str,
        order_type: str,
        product: str,
        qty: int,
        price: float,
        trigger_price: float,
    ) -> int:
        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """
                INSERT INTO orders (
                    idempotency_key, trade_id, symbol, exchange, side, order_type,
                    product, qty, filled_qty, price, trigger_price, avg_fill_price,
                    status, remarks, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, 0.0, 'CREATED', ?, ?, ?)
                """,
                (
                    idempotency_key,
                    trade_id,
                    symbol,
                    exchange,
                    side,
                    order_type,
                    product,
                    qty,
                    price,
                    trigger_price,
                    self.config.order_remarks,
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

        return await self.db.execute_write(_tx)

    async def _submit_to_broker(
        self,
        *,
        order_id: int,
        exchange: str,
        tsym: str,
        qty: int,
        side: str,
        order_type: str,
        product: str,
        price: float,
        trigger_price: float,
        tick_size: float,
    ) -> tuple[Optional[str], str, Optional[str]]:
        await self._update_order_status(order_id, status="SUBMITTED")
        try:
            resp = await self.client.place_order(
                exchange=exchange,
                tsym=tsym,
                qty=qty,
                side=side,
                order_type=order_type,
                product=product,
                price=price,
                trigger_price=trigger_price,
                tick_size=tick_size,
            )
        except (FlattradeApiError, TimeoutError, asyncio.TimeoutError, OSError) as exc:
            # Network timeout / ambiguous failure -> mark UNKNOWN and query broker order book BEFORE any retry
            await self._update_order_status(
                order_id, status="UNKNOWN", reject_reason=str(exc)
            )
            resolved = await self._check_order_book_after_timeout(
                order_id=order_id, tsym=tsym, side=side, qty=qty
            )
            if resolved is not None:
                return resolved
            return None, "UNKNOWN", str(exc)

        if resp.get("stat") != "Ok":
            emsg = str(resp.get("emsg") or "Order rejected by broker")
            await self._update_order_status(
                order_id, status="REJECTED", reject_reason=emsg
            )
            return None, "REJECTED", emsg

        broker_order_id = str(resp.get("norenordno") or "")
        await self._update_order_status(
            order_id,
            status="ACKNOWLEDGED",
            broker_order_id=broker_order_id,
        )
        return broker_order_id, "ACKNOWLEDGED", None

    async def _check_order_book_after_timeout(
        self, *, order_id: int, tsym: str, side: str, qty: int
    ) -> Optional[tuple[Optional[str], str, Optional[str]]]:
        """Query broker order book after timeout before any retry."""
        try:
            order_book = await self.client.get_order_book()
        except Exception as exc:
            logger.warning("OrderBook query after UNKNOWN failed: %s", exc)
            return None

        trantype = "B" if side.upper() in {"B", "BUY"} else "S"
        for b_ord in order_book:
            if (
                str(b_ord.get("remarks") or "") == self.config.order_remarks
                and str(b_ord.get("tsym") or "") == tsym
                and str(b_ord.get("trantype") or "").upper() == trantype
                and int(float(b_ord.get("qty") or 0)) == qty
            ):
                broker_order_id = str(b_ord.get("norenordno") or "")
                filled_qty = int(float(b_ord.get("fillshares") or 0))
                avg_prc = float(b_ord.get("avgprc") or 0.0)
                status = _map_broker_status(
                    str(b_ord.get("status") or ""), filled_qty, qty
                )
                await self._update_order_status(
                    order_id,
                    status=status,
                    broker_order_id=broker_order_id,
                    filled_qty=filled_qty,
                    avg_fill_price=avg_prc,
                )
                return broker_order_id, status, None
        return None

    async def _update_order_status(
        self,
        order_id: int,
        *,
        status: str,
        broker_order_id: Optional[str] = None,
        filled_qty: Optional[int] = None,
        avg_fill_price: Optional[float] = None,
        reject_reason: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            fields = ["status = ?", "updated_at = ?"]
            params: list[Any] = [status, now]
            if broker_order_id is not None:
                fields.append("broker_order_id = ?")
                params.append(broker_order_id)
            if filled_qty is not None:
                fields.append("filled_qty = ?")
                params.append(filled_qty)
            if avg_fill_price is not None:
                fields.append("avg_fill_price = ?")
                params.append(avg_fill_price)
            if reject_reason is not None:
                fields.append("reject_reason = ?")
                params.append(reject_reason)
            params.append(order_id)
            conn.execute(
                f"UPDATE orders SET {', '.join(fields)} WHERE id = ?",
                tuple(params),
            )

        await self.db.execute_write(_tx)
