"""Thin wrapper around Flattrade PiConnect API v2 REST and WebSocket endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any, Callable, Optional

import requests
import websockets

logger = logging.getLogger(__name__)

BASE_REST_URL = "https://piconnect.flattrade.in/PiConnectTP"
BASE_WS_URL = "wss://piconnect.flattrade.in/PiConnectWSTp/"


class FlattradeApiError(RuntimeError):
    """Raised on Flattrade REST/transport errors."""


class FlattradeApiHelper:
    """Lightweight Noren/PiConnect API v2 helper with explicit timeouts and WS thread."""

    def __init__(
        self,
        *,
        base_url: str = BASE_REST_URL,
        ws_url: str = BASE_WS_URL,
        timeout_sec: float = 10.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.ws_url = ws_url
        self.timeout_sec = timeout_sec
        self._session = session or requests.Session()
        self.userid: str = ""
        self.actid: str = ""
        self.susertoken: str = ""

        # WebSocket background thread state
        self._ws_thread: Optional[threading.Thread] = None
        self._ws_stop = threading.Event()
        self._ws_loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_conn: Any = None
        self._subscriptions: set[str] = set()

    def set_session(self, userid: str, susertoken: str, actid: Optional[str] = None) -> None:
        """Bind user ID and daily session token (read from shared token.json)."""
        self.userid = userid.strip()
        self.actid = (actid or userid).strip()
        self.susertoken = susertoken.strip()

    def _post(self, endpoint: str, payload: dict[str, Any]) -> Any:
        if not self.userid or not self.susertoken:
            raise FlattradeApiError("Flattrade session not initialized")
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        body = f"jData={json.dumps(payload)}&jKey={self.susertoken}"
        try:
            resp = self._session.post(
                url,
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            raise FlattradeApiError(f"REST {endpoint} failed: {exc}") from exc
        except ValueError as exc:
            raise FlattradeApiError(f"REST {endpoint} returned invalid JSON") from exc

    # --- Read-Only Market & Account Endpoints ---

    def get_limits(self) -> dict[str, Any]:
        return self._post("Limits", {"uid": self.userid, "actid": self.actid})

    def get_quotes(self, exchange: str, token: str) -> dict[str, Any]:
        return self._post(
            "GetQuotes",
            {"uid": self.userid, "exch": exchange, "token": str(token)},
        )

    def searchscrip(self, exchange: str, searchtext: str) -> dict[str, Any]:
        return self._post(
            "SearchScrip",
            {"uid": self.userid, "exch": exchange, "stext": searchtext},
        )

    def get_order_book(self) -> list[dict[str, Any]]:
        res = self._post("OrderBook", {"uid": self.userid})
        if isinstance(res, list):
            return res
        if isinstance(res, dict) and res.get("stat") == "Not_Ok":
            # Flattrade returns Not_Ok with "no data" when order book is empty
            emsg = str(res.get("emsg", "")).lower()
            if "no data" in emsg or "empty" in emsg:
                return []
            raise FlattradeApiError(f"OrderBook error: {res.get('emsg')}")
        return []

    def single_order_history(self, orderno: str) -> list[dict[str, Any]]:
        res = self._post("SingleOrdHist", {"uid": self.userid, "norenordno": str(orderno)})
        if isinstance(res, list):
            return res
        if isinstance(res, dict) and res.get("stat") == "Not_Ok":
            emsg = str(res.get("emsg", "")).lower()
            if "no data" in emsg:
                return []
            raise FlattradeApiError(f"SingleOrdHist error: {res.get('emsg')}")
        return []

    def get_positions(self) -> list[dict[str, Any]]:
        res = self._post("PositionBook", {"uid": self.userid, "actid": self.actid})
        if isinstance(res, list):
            return res
        if isinstance(res, dict) and res.get("stat") == "Not_Ok":
            emsg = str(res.get("emsg", "")).lower()
            if "no data" in emsg or "empty" in emsg:
                return []
            raise FlattradeApiError(f"PositionBook error: {res.get('emsg')}")
        return []

    # --- Order Mutation Endpoints ---

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = {"uid": self.userid, "actid": self.actid, **payload}
        return self._post("PlaceOrder", data)

    def modify_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = {"uid": self.userid, **payload}
        return self._post("ModifyOrder", data)

    def cancel_order(self, orderno: str) -> dict[str, Any]:
        return self._post("CancelOrder", {"uid": self.userid, "norenordno": str(orderno)})

    # --- WebSocket Feed (Background Thread with Exponential Backoff) ---

    def start_websocket(
        self,
        *,
        on_tick: Callable[[dict[str, Any]], None],
        on_order: Callable[[dict[str, Any]], None],
        on_open: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        """Start PiConnectWSTp WebSocket listener in a daemon thread."""
        if self._ws_thread and self._ws_thread.is_alive():
            return
        self._ws_stop.clear()
        self._ws_thread = threading.Thread(
            target=self._run_ws_thread,
            args=(on_tick, on_order, on_open, on_error),
            name="flattrade-ws",
            daemon=True,
        )
        self._ws_thread.start()

    def stop_websocket(self) -> None:
        """Signal WebSocket thread to stop and wait briefly."""
        self._ws_stop.set()
        if self._ws_loop and self._ws_conn:
            try:
                asyncio.run_coroutine_threadsafe(self._ws_conn.close(), self._ws_loop)
            except Exception:
                pass
        if self._ws_thread and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=3.0)

    def subscribe(self, keys: list[str]) -> None:
        """Subscribe to exchange|token keys (e.g., ['NFO|12345'])."""
        self._subscriptions.update(keys)
        if self._ws_loop and self._ws_conn and keys:
            msg = json.dumps({"t": "t", "k": "#".join(keys)})
            try:
                asyncio.run_coroutine_threadsafe(self._ws_conn.send(msg), self._ws_loop)
            except Exception:
                pass

    def _run_ws_thread(
        self,
        on_tick: Callable[[dict[str, Any]], None],
        on_order: Callable[[dict[str, Any]], None],
        on_open: Optional[Callable[[], None]],
        on_error: Optional[Callable[[Exception], None]],
    ) -> None:
        loop = asyncio.new_event_loop()
        self._ws_loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._ws_loop_forever(on_tick, on_order, on_open, on_error))
        finally:
            loop.close()

    async def _ws_loop_forever(
        self,
        on_tick: Callable[[dict[str, Any]], None],
        on_order: Callable[[dict[str, Any]], None],
        on_open: Optional[Callable[[], None]],
        on_error: Optional[Callable[[Exception], None]],
    ) -> None:
        backoff = 1.0
        while not self._ws_stop.is_set():
            try:
                async with websockets.connect(self.ws_url, ping_interval=20, ping_timeout=10) as ws:
                    self._ws_conn = ws
                    auth_msg = {
                        "t": "c",
                        "uid": self.userid,
                        "actid": self.actid,
                        "susertoken": self.susertoken,
                        "source": "API",
                    }
                    await ws.send(json.dumps(auth_msg))
                    if self._subscriptions:
                        await ws.send(json.dumps({"t": "t", "k": "#".join(sorted(self._subscriptions))}))
                    backoff = 1.0
                    if on_open:
                        on_open()

                    while not self._ws_stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
                        except asyncio.TimeoutError:
                            await ws.send(json.dumps({"t": "h"}))
                            continue

                        data = json.loads(raw)
                        msg_type = data.get("t")
                        if msg_type in ("tk", "tf"):
                            on_tick(data)
                        elif msg_type == "om":
                            on_order(data)
            except Exception as exc:
                self._ws_conn = None
                if self._ws_stop.is_set():
                    break
                logger.warning("Flattrade WS error: %s (reconnecting in %.1fs)", exc, backoff)
                if on_error:
                    on_error(exc)
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)
