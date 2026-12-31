"""Atomic daily Flattrade OAuth + TOTP token generator.

Intended to run once daily (e.g., 08:45 AM IST via cron/systemd) on the
whitelisted static IP. Writes ~/shared/token.json atomically so consumer bots
(flattrade_bot, algo_engine) only ever read a complete, validated token.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import struct
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

import requests
from dotenv import load_dotenv

try:
    import pyotp  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback for minimal test envs
    pyotp = None

logger = logging.getLogger("flattrade_auth")

IST = timezone(timedelta(hours=5, minutes=30))

AUTH_SESSION_URL = "https://authapi.flattrade.in/auth/session"
FT_AUTH_URL = "https://authapi.flattrade.in/ftauth"
API_TOKEN_URL = "https://authapi.flattrade.in/trade/apitoken"


def _generate_totp(secret: str) -> str:
    """Generate 6-digit TOTP using pyotp if available, else RFC 6238 stdlib."""
    cleaned = secret.strip().replace(" ", "").upper()
    if pyotp is not None:
        return pyotp.TOTP(cleaned).now()

    padding = "=" * ((8 - len(cleaned) % 8) % 8)
    key = base64.b32decode(cleaned + padding, casefold=True)
    counter = int(time.time()) // 30
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{code:06d}"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_trading_day(
    target_date: date,
    holidays: frozenset[date] = frozenset(),
) -> bool:
    """Return False on weekends (Sat/Sun) or configured NSE holidays."""
    if target_date.weekday() >= 5:
        return False
    return target_date not in holidays


def parse_holidays_env(raw: str | None) -> frozenset[date]:
    if not raw or not raw.strip():
        return frozenset()
    out: set[date] = set()
    for part in raw.split(","):
        s = part.strip()
        if s:
            out.add(date.fromisoformat(s))
    return frozenset(out)


def send_telegram_alert(
    bot_token: str,
    admin_user_id: str | int,
    message: str,
    *,
    post_fn: Callable[..., Any] = requests.post,
) -> bool:
    """Send a failure notification to ADMIN_USER_ID without leaking credentials."""
    if not bot_token or not admin_user_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        resp = post_fn(
            url,
            json={"chat_id": int(admin_user_id), "text": message},
            timeout=10,
        )
        return bool(getattr(resp, "ok", False))
    except Exception as exc:
        logger.warning("Failed to send Telegram alert: %s", exc)
        return False


def atomic_write_token(
    token_path: Path,
    payload: dict[str, Any],
) -> None:
    """Write payload to <token_path>.tmp, fsync, chmod 0600, and os.replace()."""
    token_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = token_path.with_name(f"{token_path.name}.tmp")
    data = json.dumps(payload, indent=2)

    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass  # Best-effort on Windows
        os.replace(tmp_path, token_path)
        try:
            os.chmod(token_path, 0o600)
        except OSError:
            pass
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def exchange_flattrade_token(
    *,
    user_id: str,
    password: str,
    totp_secret: str,
    api_key: str,
    api_secret: str,
    session: Optional[requests.Session] = None,
    totp_fn: Callable[[str], str] = _generate_totp,
) -> str:
    """Perform Flattrade's 3-step OAuth + TOTP session exchange and return token."""
    http = session or requests.Session()
    headers = {
        "User-Agent": "flattrade_bot/2.1",
        "Accept": "application/json",
    }

    # Step 1: Obtain session ID (sid)
    r1 = http.post(AUTH_SESSION_URL, headers=headers, timeout=15)
    r1.raise_for_status()
    sid = r1.text.strip().strip('"')
    if not sid:
        raise RuntimeError("Empty session ID from Flattrade /auth/session")

    # Step 2: Submit credentials + TOTP
    totp_code = totp_fn(totp_secret)
    r2 = http.post(
        FT_AUTH_URL,
        json={
            "UserName": user_id,
            "Password": _sha256_hex(password),
            "App": "",
            "PAN_DOB": totp_code,
            "Sid": sid,
            "Override": "Y",
            "Source": "AUTHSESSION",
        },
        headers=headers,
        timeout=15,
    )
    r2.raise_for_status()
    auth_data = r2.json()
    redirect_url = auth_data.get("RedirectURL") or ""
    if not redirect_url:
        emsg = auth_data.get("emsg") or "Missing RedirectURL in ftauth response"
        raise RuntimeError(f"Flattrade ftauth failed: {emsg}")

    parsed_qs = parse_qs(urlparse(redirect_url).query)
    request_code = (parsed_qs.get("code") or [""])[0]
    if not request_code:
        raise RuntimeError("Missing OAuth request_code in RedirectURL")

    # Step 3: Exchange request_code for API token
    api_secret_hash = _sha256_hex(f"{api_key}{request_code}{api_secret}")
    r3 = http.post(
        API_TOKEN_URL,
        json={
            "api_key": api_key,
            "request_code": request_code,
            "api_secret": api_secret_hash,
        },
        headers=headers,
        timeout=15,
    )
    r3.raise_for_status()
    token_data = r3.json()

    if token_data.get("stat") != "Ok":
        emsg = token_data.get("emsg") or "Unknown token exchange error"
        raise RuntimeError(f"Flattrade apitoken rejected: {emsg}")

    token = (token_data.get("token") or token_data.get("susertoken") or "").strip()
    if not token:
        raise RuntimeError("Flattrade apitoken returned stat=Ok but empty token")

    return token


def run_daily_auth(
    *,
    token_path: Optional[Path] = None,
    now_ist: Optional[datetime] = None,
    holidays: Optional[frozenset[date]] = None,
    exchange_fn: Callable[..., str] = exchange_flattrade_token,
    alert_fn: Callable[[str, str | int, str], bool] = send_telegram_alert,
) -> tuple[bool, str]:
    """Run daily auth check and atomic token update.

    Returns (success, status_message). Never overwrites a valid token on failure.
    """
    current_ist = now_ist or datetime.now(IST)
    today_ist = current_ist.date()
    holiday_set = (
        holidays
        if holidays is not None
        else parse_holidays_env(os.getenv("NSE_HOLIDAYS"))
    )

    if not is_trading_day(today_ist, holiday_set):
        msg = f"Skipped Flattrade auth: {today_ist.isoformat()} is a weekend or NSE holiday."
        logger.info(msg)
        return True, msg

    target_path = (
        token_path
        or Path(os.getenv("SHARED_TOKEN_PATH", "~/shared/token.json")).expanduser()
    )
    user_id = os.getenv("FLATTRADE_USER_ID", "").strip()
    password = os.getenv("FLATTRADE_PASSWORD", "").strip()
    totp_secret = os.getenv("FLATTRADE_TOTP_SECRET", "").strip()
    api_key = os.getenv("FLATTRADE_API_KEY", "").strip()
    api_secret = os.getenv("FLATTRADE_API_SECRET", "").strip()

    bot_token = os.getenv("CONTROL_BOT_TOKEN", "").strip()
    admin_user_id = os.getenv("ADMIN_USER_ID", "").strip()

    missing = [
        name
        for name, val in (
            ("FLATTRADE_USER_ID", user_id),
            ("FLATTRADE_PASSWORD", password),
            ("FLATTRADE_TOTP_SECRET", totp_secret),
            ("FLATTRADE_API_KEY", api_key),
            ("FLATTRADE_API_SECRET", api_secret),
        )
        if not val
    ]
    if missing:
        err = f"Flattrade auth aborted: missing env vars {', '.join(missing)}"
        logger.error(err)
        if bot_token and admin_user_id:
            alert_fn(bot_token, admin_user_id, f"[AUTH ERROR] {err}")
        return False, err

    try:
        token = exchange_fn(
            user_id=user_id,
            password=password,
            totp_secret=totp_secret,
            api_key=api_key,
            api_secret=api_secret,
        )
        payload = {
            "user_id": user_id,
            "token": token,
            "generated_at_ist": current_ist.isoformat(),
            "trade_date": today_ist.isoformat(),
        }
        atomic_write_token(target_path, payload)
        logger.info("Updated Flattrade token atomically for %s", today_ist.isoformat())
        return True, f"Token updated for {today_ist.isoformat()}"
    except Exception as exc:
        err = f"Flattrade daily auth failed for {today_ist.isoformat()}: {exc}"
        logger.error(err)
        if bot_token and admin_user_id:
            alert_fn(
                bot_token,
                admin_user_id,
                f"[AUTH FAILED] {err}\nExisting token.json was left untouched.",
            )
        return False, err


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_dotenv(override=False)
    ok, _ = run_daily_auth()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
