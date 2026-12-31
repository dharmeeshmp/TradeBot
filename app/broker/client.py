"""Production Flattrade API v2 client with paper-trade stub and thread-safe WS fan-out."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from app.broker.api_helper import FlattradeApiError, FlattradeApiHelper
from app.config import Config
from app.parser.signal_parser import ProductType

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

ALLOWED_ORDER_TYPES = frozenset({"LMT", "SL-LMT"})
DISALLOWED_ORDER_TYPES = frozenset({"MKT", "SL-MKT", "MARKET", "SL-M", "CO", "BO"})
EQUITY_EXCHANGES = frozenset({"NSE", "BSE"})
FNO_EXCHANGES = frozenset({"NFO", "BFO", "MCX", "CDS"})


class BrokerError(RuntimeError):
    """Raised on broker validation, token, or contract resolution errors."""


class TokenError(BrokerError):
    """Raised when shared token.json is missing, unreadable, or stale."""


@dataclass(frozen=True, slots=True)
class OptionContract:
    """Resolved option contract metadata from Flattrade SearchScrip."""

    tsym: str
    token: str
    exchange: str
    lot_size: int
    tick_size: float
    expiry: str


def round_to_tick(price: float, tick_size: float = 0.05) -> float:
    """Round price to the nearest valid exchange tick size."""
    if tick_size <= 0:
        raise ValueError("tick_size must be > 0")
    ticks = round(price / tick_size)
    return round(ticks * tick_size, 2)


def map_product_code(product: ProductType | str, exchange: str) -> str:
    """Map instrument-independent product type to Flattrade API v2 prd code.

    - Equity Cash Delivery -> "C" (CNC)
    - F&O Carryforward / Normal -> "M" (NRML)
    - Intraday -> "I" (MIS)
    - MTF -> "F"
    """
    exch = exchange.strip().upper()
    if isinstance(product, ProductType):
        prod_str = product.value
    else:
        prod_str = str(product).strip().upper()

    if prod_str in {"C", "M", "I", "F"}:
        return prod_str
    if prod_str == "MTF":
        return "F"
    if prod_str == "INTRADAY":
        return "I"
    if prod_str == "DELIVERY":
        if exch in EQUITY_EXCHANGES:
            return "C"
        if exch in FNO_EXCHANGES:
            return "M"
        raise ValueError(f"Unsupported exchange {exchange!r} for DELIVERY product")

    raise ValueError(f"Unsupported product {product!r}")


def _parse_expiry_date(exd: str) -> Optional[datetime]:
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(exd.strip().upper(), fmt)
        except ValueError:
            continue
    return None


class FlattradeClient:
    """Async-friendly Flattrade API v2 client with shared token & WS tracking."""

    def __init__(
        self,
        config: Config,
        *,
        api: Optional[FlattradeApiHelper] = None,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        self.config = config
        self.api = api or FlattradeApiHelper()
        self._loop = loop
        self._token_loaded = False

        # WebSocket freshness & callbacks
        self.last_tick_ts: dict[str, float] = {}
        self.last_ws_heartbeat: float = 0.0
        self.ws_connected: bool = False
        self._tick_listeners: list[Callable[[dict[str, Any]], None]] = []
        self._order_listeners: list[Callable[[dict[str, Any]], None]] = []

        # In-memory simulator store for PAPER_TRADE=True
        self._paper_orders: dict[str, dict[str, Any]] = {}

    def load_shared_token(self, *, verify_trade_date: bool = True) -> dict[str, Any]:
        """Read ~/shared/token.json read-only and bind session to api_helper."""
        path: Path = self.config.shared_token_path
        if not path.exists():
            raise TokenError(f"Shared token file not found: {path}")

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise TokenError(f"Failed to parse shared token.json: {exc}") from exc

        token = str(data.get("token") or data.get("susertoken") or "").strip()
        user_id = str(data.get("user_id") or "").strip()
        trade_date = str(data.get("trade_date") or "").strip()

        if not token or not user_id:
            raise TokenError("token.json missing required 'user_id' or 'token'")

        if verify_trade_date:
            today_ist = datetime.now(IST).date().isoformat()
            if trade_date != today_ist:
                raise TokenError(
                    f"Stale token.json: trade_date={trade_date!r} != today={today_ist!r}"
                )

        self.api.set_session(userid=user_id, susertoken=token)
        self._token_loaded = True
        return data

    # --- Thread-Safe WebSocket Fan-Out ---

    def add_tick_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._tick_listeners.append(cb)

    def add_order_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._order_listeners.append(cb)

    def start_websocket(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        self._loop = loop or self._loop or asyncio.get_running_loop()
        self.api.start_websocket(
            on_tick=self._on_tick_thread,
            on_order=self._on_order_thread,
            on_open=self._on_ws_open_thread,
            on_error=self._on_ws_error_thread,
        )

    def stop_websocket(self) -> None:
        self.api.stop_websocket()
        self.ws_connected = False

    def subscribe(self, keys: list[str]) -> None:
        self.api.subscribe(keys)

    def is_ws_stale(self, stale_sec: float = 15.0) -> bool:
        """Return True if WebSocket is disconnected or heartbeat/ticks are older than stale_sec."""
        if not self.ws_connected or self.last_ws_heartbeat <= 0:
            return True
        return (time.monotonic() - self.last_ws_heartbeat) > stale_sec

    def _dispatch_to_loop(self, fn: Callable[..., None], *args: Any) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        self._loop.call_soon_threadsafe(fn, *args)

    def _on_ws_open_thread(self) -> None:
        now = time.monotonic()
        self._dispatch_to_loop(self._handle_ws_open, now)

    def _handle_ws_open(self, now: float) -> None:
        self.ws_connected = True
        self.last_ws_heartbeat = now

    def _on_ws_error_thread(self, exc: Exception) -> None:
        self._dispatch_to_loop(self._handle_ws_error, exc)

    def _handle_ws_error(self, _exc: Exception) -> None:
        self.ws_connected = False

    def _on_tick_thread(self, msg: dict[str, Any]) -> None:
        now = time.monotonic()
        self._dispatch_to_loop(self._handle_tick, msg, now)

    def _handle_tick(self, msg: dict[str, Any], now: float) -> None:
        self.last_ws_heartbeat = now
        tk = str(msg.get("tk") or "")
        if tk:
            self.last_tick_ts[tk] = now
        for cb in self._tick_listeners:
            try:
                cb(msg)
            except Exception as exc:
                logger.exception("Tick listener error: %s", exc)

    def _on_order_thread(self, msg: dict[str, Any]) -> None:
        now = time.monotonic()
        self._dispatch_to_loop(self._handle_order, msg, now)

    def _handle_order(self, msg: dict[str, Any], now: float) -> None:
        self.last_ws_heartbeat = now
        for cb in self._order_listeners:
            try:
                cb(msg)
            except Exception as exc:
                logger.exception("Order listener error: %s", exc)

    # --- Dynamic Contract Master / SearchScrip ---

    async def resolve_option_contract(
        self,
        index: str,
        strike: int,
        opt_type: str,
        preferred_expiry: Optional[str] = None,
    ) -> OptionContract:
        """Resolve active option contract dynamically via Flattrade SearchScrip."""
        idx = index.strip().upper()
        opt = opt_type.strip().upper()
        if opt not in {"CE", "PE"}:
            raise BrokerError(f"Invalid option type: {opt_type!r}")

        if idx == "NIFTY":
            exchange = "NFO"
        elif idx == "SENSEX":
            if not self.config.allow_bfo:
                raise BrokerError("SENSEX (BFO) execution blocked: ALLOW_BFO=False")
            exchange = "BFO"
        else:
            raise BrokerError(f"Unsupported index for option lookup: {index!r}")

        search_text = f"{idx} {strike} {opt}"
        res = await asyncio.to_thread(self.api.searchscrip, exchange, search_text)
        if not isinstance(res, dict) or res.get("stat") != "Ok":
            emsg = res.get("emsg") if isinstance(res, dict) else "Invalid response"
            raise BrokerError(f"SearchScrip failed for {search_text}: {emsg}")

        candidates: list[tuple[datetime, dict[str, Any]]] = []
        for item in res.get("values") or []:
            if str(item.get("optt", "")).upper() != opt:
                continue
            try:
                item_strike = int(float(item.get("strprc", 0)))
            except (TypeError, ValueError):
                continue
            if item_strike != strike:
                continue

            exd = str(item.get("exd") or "").strip()
            if preferred_expiry and exd.upper() != preferred_expiry.strip().upper():
                continue

            exp_dt = _parse_expiry_date(exd) or datetime.max
            candidates.append((exp_dt, item))

        if not candidates:
            raise BrokerError(
                f"No matching contract found on {exchange} for {search_text}"
            )

        candidates.sort(key=lambda pair: pair[0])
        _, chosen = candidates[0]

        lot_size = int(float(chosen.get("ls") or 0))
        tick_size = float(chosen.get("ti") or 0.05)
        if lot_size <= 0:
            raise BrokerError(f"Invalid lot_size in SearchScrip for {chosen.get('tsym')}")

        return OptionContract(
            tsym=str(chosen["tsym"]),
            token=str(chosen["token"]),
            exchange=str(chosen.get("exch") or exchange),
            lot_size=lot_size,
            tick_size=tick_size,
            expiry=str(chosen.get("exd") or ""),
        )

    # --- Broker REST Methods ---

    async def get_limits(self) -> dict[str, Any]:
        return await asyncio.to_thread(self.api.get_limits)

    async def get_quotes(self, exchange: str, token: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.api.get_quotes, exchange, token)

    async def get_order_book(self) -> list[dict[str, Any]]:
        if self.config.paper_trade and not self._token_loaded:
            return list(self._paper_orders.values())
        return await asyncio.to_thread(self.api.get_order_book)

    async def single_order_history(self, orderno: str) -> list[dict[str, Any]]:
        if self.config.paper_trade and orderno.startswith("PAPER-"):
            order = self._paper_orders.get(orderno)
            return [order] if order else []
        return await asyncio.to_thread(self.api.single_order_history, orderno)

    async def get_positions(self) -> list[dict[str, Any]]:
        if self.config.paper_trade and not self._token_loaded:
            return []
        return await asyncio.to_thread(self.api.get_positions)

    async def place_order(
        self,
        *,
        exchange: str,
        tsym: str,
        qty: int,
        side: str,
        order_type: str,
        product: ProductType | str,
        price: float,
        trigger_price: float = 0.0,
        tick_size: float = 0.05,
        retention: str = "DAY",
    ) -> dict[str, Any]:
        """Place an order (LMT or SL-LMT only) tagged with ORDER_REMARKS."""
        prctyp = order_type.strip().upper()
        if prctyp in DISALLOWED_ORDER_TYPES or prctyp not in ALLOWED_ORDER_TYPES:
            raise BrokerError(
                f"Order type {order_type!r} is disallowed; Flattrade API v2 permits LMT and SL-LMT only"
            )
        if qty <= 0:
            raise BrokerError(f"Order qty must be > 0, got {qty}")

        trantype = side.strip().upper()
        if trantype in {"BUY", "B"}:
            trantype = "B"
        elif trantype in {"SELL", "S"}:
            trantype = "S"
        else:
            raise BrokerError(f"Invalid order side: {side!r}")

        prd = map_product_code(product, exchange)
        rounded_price = round_to_tick(price, tick_size)
        rounded_trg = round_to_tick(trigger_price, tick_size) if trigger_price > 0 else 0.0

        if prctyp == "SL-LMT" and rounded_trg <= 0:
            raise BrokerError("SL-LMT order requires trigger_price > 0")

        payload: dict[str, Any] = {
            "ordersource": "API",
            "exch": exchange.strip().upper(),
            "tsym": tsym,
            "qty": str(qty),
            "prc": f"{rounded_price:.2f}",
            "trgprc": f"{rounded_trg:.2f}" if prctyp == "SL-LMT" else "0",
            "prd": prd,
            "trantype": trantype,
            "prctyp": prctyp,
            "ret": retention,
            "remarks": self.config.order_remarks,
        }

        if self.config.paper_trade:
            orderno = f"PAPER-{uuid.uuid4().hex[:10].upper()}"
            sim_record = {
                "norenordno": orderno,
                "tsym": tsym,
                "exch": payload["exch"],
                "qty": str(qty),
                "fillshares": str(qty) if prctyp == "LMT" else "0",
                "prc": payload["prc"],
                "trgprc": payload["trgprc"],
                "avgprc": payload["prc"],
                "prd": prd,
                "trantype": trantype,
                "prctyp": prctyp,
                "status": "COMPLETE" if prctyp == "LMT" else "TRIGGER_PENDING",
                "remarks": self.config.order_remarks,
            }
            self._paper_orders[orderno] = sim_record
            return {"stat": "Ok", "norenordno": orderno}

        return await asyncio.to_thread(self.api.place_order, payload)

    async def modify_order(
        self,
        *,
        orderno: str,
        exchange: str,
        tsym: str,
        qty: int,
        order_type: str,
        price: float,
        trigger_price: float = 0.0,
        tick_size: float = 0.05,
    ) -> dict[str, Any]:
        """Modify an existing order (LMT or SL-LMT only)."""
        prctyp = order_type.strip().upper()
        if prctyp in DISALLOWED_ORDER_TYPES or prctyp not in ALLOWED_ORDER_TYPES:
            raise BrokerError(
                f"Order type {order_type!r} is disallowed; Flattrade API v2 permits LMT and SL-LMT only"
            )

        rounded_price = round_to_tick(price, tick_size)
        rounded_trg = round_to_tick(trigger_price, tick_size) if trigger_price > 0 else 0.0

        if self.config.paper_trade:
            if orderno in self._paper_orders:
                self._paper_orders[orderno]["prc"] = f"{rounded_price:.2f}"
                if prctyp == "SL-LMT":
                    self._paper_orders[orderno]["trgprc"] = f"{rounded_trg:.2f}"
                self._paper_orders[orderno]["prctyp"] = prctyp
            return {"stat": "Ok", "result": orderno}

        payload = {
            "norenordno": str(orderno),
            "exch": exchange.strip().upper(),
            "tsym": tsym,
            "qty": str(qty),
            "prctyp": prctyp,
            "prc": f"{rounded_price:.2f}",
        }
        if prctyp == "SL-LMT":
            payload["trgprc"] = f"{rounded_trg:.2f}"
        return await asyncio.to_thread(self.api.modify_order, payload)

    async def cancel_order(self, orderno: str) -> dict[str, Any]:
        """Cancel an open/pending order."""
        if self.config.paper_trade:
            if orderno in self._paper_orders:
                self._paper_orders[orderno]["status"] = "CANCELED"
            return {"stat": "Ok", "result": orderno}
        return await asyncio.to_thread(self.api.cancel_order, orderno)
