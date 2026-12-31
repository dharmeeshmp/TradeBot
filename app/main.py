"""Reconciliation-first startup entrypoint and asyncio task orchestrator."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from datetime import datetime, timedelta, timezone

from app.broker.client import FlattradeClient, TokenError
from app.config import Config, ConfigError, load_config
from app.db import Database
from app.engine.capital_guard import CapitalGuard
from app.engine.executor import OrderExecutor
from app.engine.position_manager import PositionManager
from app.engine.reconciliation import ReconciliationEngine
from app.engine.trailing_sl import TrailingSLManager
from app.monitoring.alerts import TelegramAlerter
from app.monitoring.health import HealthMonitor
from app.risk.circuit_breaker import CircuitBreaker
from app.risk.risk_manager import RiskManager
from app.telegram.control_bot import ControlBot
from app.telegram.user_listener import UserListener

IST = timezone(timedelta(hours=5, minutes=30))
logger = logging.getLogger("flattrade_bot.main")


async def _sleep_until_next_check(stop_event: asyncio.Event, seconds: float = 300.0) -> None:
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass


async def run_bot(cfg: Config) -> None:
    """Execute the 9-step reconciliation-first startup sequence and run loops."""
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass  # Windows event loop

    # 2. Check weekend / NSE holiday calendar before auth/API calls
    while not stop_event.is_set():
        today_ist = datetime.now(IST).date()
        if today_ist.weekday() >= 5 or cfg.is_nse_holiday(today_ist):
            logger.info("Market closed (%s is weekend/NSE holiday); sleeping.", today_ist)
            await _sleep_until_next_check(stop_event, seconds=300.0)
        else:
            break

    if stop_event.is_set():
        return

    # 4. Init tradebot.db (WAL mode) & start single-writer coroutine
    db = Database(cfg.db_path)
    await db.init(loop=loop)

    alerter = TelegramAlerter(cfg)
    client = FlattradeClient(cfg, loop=loop)
    cb = CircuitBreaker(cfg, db, alert_fn=alerter.send_message)
    guard = CapitalGuard(cfg, db)
    executor = OrderExecutor(cfg, db, client, guard)
    pos_mgr = PositionManager(cfg, db, client, executor)
    trailing_sl = TrailingSLManager(cfg, client, executor, pos_mgr, cb)
    recon = ReconciliationEngine(cfg, db, client, alert_fn=alerter.send_message)
    health = HealthMonitor(cfg, db, client, guard, pos_mgr, cb)
    risk_mgr = RiskManager(cfg, db, cb, client)

    # Restore persisted runtime overrides if set
    if saved_cap := db.get_system_state("MAX_BOT_CAPITAL"):
        try:
            cfg.total_capital = float(saved_cap)
        except ValueError:
            pass
    if saved_grace := db.get_system_state("GRACE_POINTS"):
        try:
            cfg.grace_points = float(saved_grace)
        except ValueError:
            pass

    # 3. Validate shared ~/shared/token.json (read-only)
    try:
        client.load_shared_token(verify_trade_date=not cfg.paper_trade)
    except TokenError as exc:
        logger.error("Shared token validation failed: %s", exc)
        if not cfg.paper_trade:
            await cb.trip(f"Startup token validation failed: {exc}", event_type="TOKEN_INVALID")
            await db.close()
            return

    # 5 & 6. Connect Flattrade API v2 & run reconciliation BEFORE enabling new entries
    recon_res = await recon.reconcile(trigger="STARTUP")
    if not recon_res.ok:
        logger.critical("Startup reconciliation failed; SAFE_MODE active.")

    # 7. Connect WebSocket & wire tick updates to health + trailing SL
    def _on_tick(msg: dict) -> None:
        tsym = str(msg.get("ts") or "")
        if tsym and msg.get("lp"):
            ltp = float(msg["lp"])
            health.ltp_by_symbol[tsym] = ltp
            loop.create_task(trailing_sl.on_tick(symbol=tsym, ltp=ltp))

    client.add_tick_listener(_on_tick)
    if not cfg.paper_trade:
        client.start_websocket(loop=loop)
        await asyncio.sleep(2.0)

    # 8. Start user_listener & control_bot
    control_bot = ControlBot(
        config=cfg,
        db=db,
        client=client,
        reconciliation=recon,
        position_manager=pos_mgr,
        circuit_breaker=cb,
        health=health,
        alerter=alerter,
    )
    user_listener = UserListener(
        config=cfg,
        db=db,
        client=client,
        risk_manager=risk_mgr,
        capital_guard=guard,
        executor=executor,
        position_manager=pos_mgr,
        trailing_sl=trailing_sl,
        alerter=alerter,
        health=health,
    )

    control_bot.start(loop=loop)
    if not cfg.paper_trade:
        await user_listener.start()

    # 9. Enable new entries only if all checks pass, then send Bot Online ping
    all_ok = recon_res.ok and not cb.is_safe_mode()
    if all_ok:
        await db.set_system_state("TRADING_ENABLED", "true")
    await alerter.send_bot_online(
        paper_trade=cfg.paper_trade,
        safe_mode=cb.is_safe_mode(),
        total_capital=cfg.total_capital,
        grace_points=cfg.grace_points,
    )

    # Background monitor loop (SL-LMT escalation, force square-off, periodic recon)
    async def _monitor_loop() -> None:
        tick_count = 0
        while not stop_event.is_set():
            try:
                for pos in pos_mgr.list_open_positions():
                    ltp = health.ltp_by_symbol.get(pos.symbol, pos.avg_entry_price)
                    await trailing_sl.check_sl_escalation(symbol=pos.symbol, ltp=ltp)
                await trailing_sl.check_force_squareoff(ltp_by_symbol=health.ltp_by_symbol)
                tick_count += 1
                if tick_count % 60 == 0:
                    await recon.reconcile(trigger="PERIODIC")
            except Exception as exc:
                logger.exception("Monitor loop error: %s", exc)
            await _sleep_until_next_check(stop_event, seconds=1.0)

    monitor_task = loop.create_task(_monitor_loop(), name="position-monitor")
    await stop_event.wait()

    # Graceful shutdown
    monitor_task.cancel()
    await control_bot.stop()
    await user_listener.stop()
    client.stop_websocket()
    await db.close()


def main() -> int:
    try:
        cfg = load_config(require_secrets=False)
        if not cfg.paper_trade:
            cfg.validate(require_secrets=True)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    asyncio.run(run_bot(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
