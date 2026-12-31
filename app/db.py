"""SQLite (WAL mode) persistence layer with bounded async writer queue."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    msg_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    raw_text TEXT NOT NULL,
    action TEXT NOT NULL,
    index_name TEXT,
    option_type TEXT,
    strike INTEGER,
    entry_low REAL,
    entry_high REAL,
    stop_loss REAL,
    target REAL,
    product TEXT,
    reason TEXT,
    reply_to_msg_id INTEGER,
    is_edited INTEGER NOT NULL DEFAULT 0,
    signal_ts TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processed_signals (
    msg_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    status TEXT NOT NULL,
    processed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER REFERENCES signals(id),
    symbol TEXT NOT NULL,
    exchange TEXT NOT NULL,
    index_name TEXT NOT NULL,
    option_type TEXT NOT NULL,
    strike INTEGER NOT NULL,
    qty INTEGER NOT NULL,
    entry_price REAL,
    exit_price REAL,
    initial_sl REAL NOT NULL,
    current_sl REAL NOT NULL,
    target REAL,
    status TEXT NOT NULL,
    gross_pnl REAL DEFAULT 0.0,
    charges REAL DEFAULT 0.0,
    net_pnl REAL DEFAULT 0.0,
    remarks TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    trade_id INTEGER REFERENCES trades(id),
    broker_order_id TEXT,
    parent_order_id TEXT,
    symbol TEXT NOT NULL,
    exchange TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    product TEXT NOT NULL,
    qty INTEGER NOT NULL,
    filled_qty INTEGER NOT NULL DEFAULT 0,
    price REAL NOT NULL,
    trigger_price REAL DEFAULT 0.0,
    avg_fill_price REAL DEFAULT 0.0,
    status TEXT NOT NULL,
    remarks TEXT NOT NULL,
    reject_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    symbol TEXT PRIMARY KEY,
    trade_id INTEGER NOT NULL REFERENCES trades(id),
    exchange TEXT NOT NULL,
    product TEXT NOT NULL,
    qty INTEGER NOT NULL,
    entry_price REAL NOT NULL,
    current_sl REAL NOT NULL,
    sl_order_id TEXT,
    target REAL,
    status TEXT NOT NULL,
    remarks TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS capital_reservations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id INTEGER REFERENCES trades(id),
    symbol TEXT NOT NULL,
    amount REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    released_at TEXT
);

CREATE TABLE IF NOT EXISTS pnl_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id INTEGER NOT NULL REFERENCES trades(id),
    trade_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    qty INTEGER NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    charges REAL NOT NULL,
    net_pnl REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bot_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_trade_id ON orders(trade_id);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
CREATE INDEX IF NOT EXISTS idx_capital_res_status ON capital_reservations(status);
CREATE INDEX IF NOT EXISTS idx_pnl_trade_date ON pnl_journal(trade_date);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class _WriteJob:
    fn: Callable[[sqlite3.Connection], Any]
    future: Optional[asyncio.Future[Any]] = None


class Database:
    """Thread-safe async SQLite wrapper using WAL mode and a single writer coroutine."""

    def __init__(self, db_path: Path | str, *, queue_maxsize: int = 1000) -> None:
        self.db_path = Path(db_path)
        self._queue_maxsize = queue_maxsize
        self._conn: Optional[sqlite3.Connection] = None
        self._queue: Optional[asyncio.Queue[Optional[_WriteJob]]] = None
        self._writer_task: Optional[asyncio.Task[None]] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.dropped_events: int = 0

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected; call init() first.")
        return self._conn

    async def init(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Open SQLite connection, configure WAL pragmas, create schema, and start writer."""
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,  # Explicit BEGIN/COMMIT via `with self._conn:`
        )
        self._conn.row_factory = sqlite3.Row
        self._apply_pragmas(self._conn)
        self._conn.executescript(SCHEMA_SQL)

        self._loop = loop or asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=self._queue_maxsize)
        self._writer_task = self._loop.create_task(
            self._writer_loop(), name="sqlite-writer"
        )

    @staticmethod
    def _apply_pragmas(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")

    async def close(self) -> None:
        """Drain writer queue and close SQLite connection."""
        if self._queue is not None and self._writer_task is not None:
            await self._queue.put(None)
            await self._writer_task
            self._writer_task = None
            self._queue = None
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    async def _writer_loop(self) -> None:
        assert self._queue is not None
        while True:
            job = await self._queue.get()
            if job is None:
                self._queue.task_done()
                break
            try:
                with self.conn:
                    result = job.fn(self.conn)
                if job.future is not None and not job.future.done():
                    job.future.set_result(result)
            except Exception as exc:
                logger.exception("SQLite writer error: %s", exc)
                if job.future is not None and not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self._queue.task_done()

    async def execute_write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Run a transactional write function on the dedicated writer coroutine."""
        if self._queue is None or self._loop is None:
            raise RuntimeError("Database writer is not running.")
        fut: asyncio.Future[T] = self._loop.create_future()
        await self._queue.put(_WriteJob(fn=fn, future=fut))
        return await fut

    def _enqueue_nowait(self, fn: Callable[[sqlite3.Connection], Any]) -> None:
        if self._queue is None:
            return
        try:
            self._queue.put_nowait(_WriteJob(fn=fn, future=None))
        except asyncio.QueueFull:
            self.dropped_events += 1
            logger.warning(
                "SQLite write queue full (maxsize=%d); dropped event (total=%d)",
                self._queue_maxsize,
                self.dropped_events,
            )

    def push_write_threadsafe(self, fn: Callable[[sqlite3.Connection], Any]) -> None:
        """Safely enqueue a DB write from another thread (e.g., Flattrade WebSocket)."""
        if self._loop is None or self._loop.is_closed():
            return
        self._loop.call_soon_threadsafe(self._enqueue_nowait, fn)

    def push_event_threadsafe(
        self,
        event_type: str,
        severity: str,
        message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """Push a structured bot_events row from any thread via call_soon_threadsafe."""
        payload = json.dumps(details) if details is not None else None
        ts = utc_now_iso()

        def _insert(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO bot_events (event_type, severity, message, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (event_type, severity, message, payload, ts),
            )

        self.push_write_threadsafe(_insert)

    async def log_event(
        self,
        event_type: str,
        severity: str,
        message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """Awaitable structured event insert."""
        payload = json.dumps(details) if details is not None else None
        ts = utc_now_iso()

        def _insert(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO bot_events (event_type, severity, message, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (event_type, severity, message, payload, ts),
            )

        await self.execute_write(_insert)

    async def set_system_state(self, key: str, value: str) -> None:
        """Upsert a persistent key-value pair in system_state."""
        ts = utc_now_iso()

        def _upsert(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO system_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, ts),
            )

        await self.execute_write(_upsert)

    def get_system_state(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Read a value from system_state."""
        row = self.conn.execute(
            "SELECT value FROM system_state WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row is not None else default

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        """Execute a read-only SELECT returning one row."""
        return self.conn.execute(sql, params).fetchone()

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        """Execute a read-only SELECT returning all rows."""
        return self.conn.execute(sql, params).fetchall()
