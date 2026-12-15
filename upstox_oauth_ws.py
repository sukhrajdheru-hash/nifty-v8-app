"""
upstox_oauth_ws.py — Upstox V2/V3 Read-Only REST Client, OAuth 2.0 Login/Token Lifecycle,
and Market Data Feed V3 WebSocket Live Streamer (with pure-Python Protobuf wire + JSON decoder).
"""
from __future__ import annotations

import json
import re
import ssl
import struct
import threading
import time
import uuid
from datetime import datetime, timedelta, time as dt_time
from typing import Any, Callable, Optional
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
BASE_URL = "https://api.upstox.com"

# Strict read-only endpoint allowlist — ZERO order endpoints exist in this application.
ALLOWED_READ_ONLY_PATHS = [
    re.compile(r"^/v2/user/profile$"),
    re.compile(r"^/v3/historical-candle/intraday/[^/]+/minutes/(1|5|15)$"),
    re.compile(r"^/v3/historical-candle/[^/]+/minutes/(1|5|15)/\d{4}-\d{2}-\d{2}/\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^/v3/historical-candle/[^/]+/days/1/\d{4}-\d{2}-\d{2}/\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^/v2/option/contract$"),
    re.compile(r"^/v2/option/chain$"),
    re.compile(r"^/v2/market-quote/quotes$"),
    re.compile(r"^/v2/market-quote/ltp$"),
    re.compile(r"^/v2/charges/brokerage$"),
    re.compile(r"^/v2/market/holidays$"),
    re.compile(r"^/v2/market/holidays/\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^/v2/market/timings/\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^/v2/market/status/NSE$"),
    re.compile(r"^/v3/feed/market-data-feed/authorize$"),
]


class ReadOnlyUpstox:
    """Strict read-only Upstox V2/V3 HTTP client with allowlist enforcement."""

    def __init__(self, token: str, timeout: tuple[int, int] = (5, 20)):
        if not token or not str(token).strip():
            raise ValueError("Upstox access token is empty.")
        self._token = str(token).strip()
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "Authorization": f"Bearer {self._token}",
            "Api-Version": "2.0",
        })

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        if not isinstance(path, str) or not path.startswith("/") or "?" in path or "#" in path or "://" in path:
            raise ValueError("Non-canonical API path blocked.")
        if not any(p.fullmatch(path) for p in ALLOWED_READ_ONLY_PATHS):
            raise ValueError(f"Endpoint blocked by read-only allowlist: {path}")
        resp = self.session.get(BASE_URL + path, params=params or {}, timeout=self.timeout, allow_redirects=False)
        if 300 <= resp.status_code < 400:
            raise RuntimeError("HTTP redirect blocked by security policy.")
        if resp.status_code in (401, 403):
            raise RuntimeError(f"Upstox token invalid/expired or permission missing (HTTP {resp.status_code}).")
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or data.get("status") == "error":
            raise RuntimeError(f"Upstox API error response: {str(data)[:250]}")
        return data


# ------------------------------------------------------------------------------
# OAuth 2.0 Authorization & Token Expiry Tracker
# ------------------------------------------------------------------------------
def build_oauth_login_url(client_id: str, redirect_uri: str, state: Optional[str] = None) -> tuple[str, str]:
    """Builds official Upstox V2 OAuth authorization dialog URL."""
    if not client_id or not redirect_uri:
        raise ValueError("Both UPSTOX_API_KEY (client_id) and UPSTOX_REDIRECT_URI are required.")
    st_val = state or uuid.uuid4().hex
    query = urlencode({
        "response_type": "code",
        "client_id": client_id.strip(),
        "redirect_uri": redirect_uri.strip(),
        "state": st_val,
    })
    return f"{BASE_URL}/v2/login/authorization/dialog?{query}", st_val


def validate_oauth_state(returned_state: str, expected_state: str) -> bool:
    import hmac
    return bool(returned_state and expected_state and hmac.compare_digest(str(returned_state), str(expected_state)))


def exchange_oauth_code_for_token(
    code: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    timeout: tuple[int, int] = (5, 20),
) -> dict:
    """Exchanges OAuth authorization code for a daily Upstox access_token."""
    if not all([code, client_id, client_secret, redirect_uri]):
        raise ValueError("code, client_id, client_secret, and redirect_uri are all required.")
    resp = requests.post(
        f"{BASE_URL}/v2/login/authorization/token",
        headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
        data={
            "code": code.strip(),
            "client_id": client_id.strip(),
            "client_secret": client_secret.strip(),
            "redirect_uri": redirect_uri.strip(),
            "grant_type": "authorization_code",
        },
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OAuth token exchange failed (HTTP {resp.status_code}): {resp.text[:250]}")
    payload = resp.json()
    access_token = payload.get("access_token")
    if not access_token:
        raise RuntimeError("OAuth response did not include access_token.")
    issued_ist = datetime.now(IST)
    expires_ist = compute_upstox_token_expiry(issued_ist)
    return {
        "access_token": access_token,
        "user_id": payload.get("user_id", ""),
        "user_name": payload.get("user_name", ""),
        "email": payload.get("email", ""),
        "issued_at_ist": issued_ist.isoformat(),
        "expires_at_ist": expires_ist.isoformat(),
    }


def compute_upstox_token_expiry(issued_ist: Optional[datetime] = None) -> datetime:
    """Upstox retail access tokens expire at 03:30 AM IST the following trading day."""
    now = issued_ist or datetime.now(IST)
    target_date = now.date() if now.time() < dt_time(3, 30) else (now.date() + timedelta(days=1))
    return datetime.combine(target_date, dt_time(3, 30), tzinfo=IST)


def token_remaining_minutes(expires_at_iso: Optional[str]) -> Optional[float]:
    if not expires_at_iso:
        return None
    try:
        exp = pd.to_datetime(expires_at_iso)
        if exp.tzinfo is None:
            exp = exp.tz_localize(IST)
        else:
            exp = exp.tz_convert(IST)
        rem = (exp - datetime.now(IST)).total_seconds() / 60.0
        return round(rem, 1)
    except Exception:
        return None


# ------------------------------------------------------------------------------
# Pure-Python Protobuf Wire + JSON Decoder for Upstox Market Data Feed V3
# ------------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed varint in protobuf frame")
    raise ValueError("Truncated varint in protobuf frame")


def _parse_proto_fields(buf: bytes) -> dict[int, list[Any]]:
    fields: dict[int, list[Any]] = {}
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:  # 64-bit fixed (double/int64)
            if pos + 8 > n:
                break
            val = buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited (bytes/string/submessage)
            length, pos = _read_varint(buf, pos)
            if pos + length > n:
                break
            val = buf[pos : pos + length]
            pos += length
        elif wire_type == 5:  # 32-bit fixed (float/int32)
            if pos + 4 > n:
                break
            val = buf[pos : pos + 4]
            pos += 4
        else:
            break
        fields.setdefault(field_num, []).append(val)
    return fields


def _as_double(raw: Any) -> Optional[float]:
    if isinstance(raw, bytes) and len(raw) == 8:
        v = struct.unpack("<d", raw)[0]
        return float(v)
    return None


def decode_upstox_v3_frame(frame: bytes | str) -> dict[str, dict]:
    """
    Decode Upstox MarketDataFeedV3.proto FeedResponse.
    MarketFullFeed: ltpc=1, marketLevel=2, optionGreeks=3, marketOHLC=4,
                    atp=5, vtt=6, oi=7, iv=8.
    Quote: bidQ=1, bidP=2, askQ=3, askP=4.
    FirstLevelWithGreeks: ltpc=1, firstDepth=2, optionGreeks=3, vtt=4, oi=5, iv=6.
    """
    out: dict[str, dict] = {}
    if isinstance(frame, str):
        payload = json.loads(frame)
        for ikey, node in (payload.get("feeds") or {}).items():
            if not isinstance(node, dict):
                continue
            full = node.get("fullFeed") or {}
            mff, iff = full.get("marketFF") or {}, full.get("indexFF") or {}
            first = node.get("firstLevelWithGreeks") or {}
            ltpc = node.get("ltpc") or mff.get("ltpc") or iff.get("ltpc") or first.get("ltpc") or {}
            depth = ((mff.get("marketLevel") or {}).get("bidAskQuote") or [])
            if not depth and first.get("firstDepth"):
                depth = [first["firstDepth"]]
            q = depth[0] if depth else {}
            greeks = mff.get("optionGreeks") or first.get("optionGreeks") or {}
            out[ikey] = {
                "instrument_key": ikey, "ltp": float(ltpc.get("ltp") or 0.0),
                "ltt_ms": int(ltpc.get("ltt") or 0), "ltq": int(ltpc.get("ltq") or 0),
                "cp": float(ltpc.get("cp") or 0.0),
                "bid_price": float(q.get("bidP", q.get("bp", 0)) or 0.0),
                "ask_price": float(q.get("askP", q.get("ap", 0)) or 0.0),
                "bid_qty": int(q.get("bidQ") or 0), "ask_qty": int(q.get("askQ") or 0),
                "atp": float(mff.get("atp") or 0.0),
                "oi": float(mff.get("oi", first.get("oi", 0)) or 0.0),
                "volume": int(mff.get("vtt", first.get("vtt", 0)) or 0),
                "delta": float(greeks.get("delta") or 0.0),
                "theta": float(greeks.get("theta") or 0.0),
                "iv": float(mff.get("iv", first.get("iv", 0)) or 0.0),
                "provider_current_ts_ms": int(payload.get("currentTs") or 0),
            }
        return out

    if not isinstance(frame, (bytes, bytearray)) or not frame:
        return out
    top = _parse_proto_fields(bytes(frame))
    for entry_bytes in top.get(2, []):
        if not isinstance(entry_bytes, bytes):
            continue
        kv = _parse_proto_fields(entry_bytes)
        if 1 not in kv or 2 not in kv:
            continue
        ikey = kv[1][0].decode("utf-8", errors="strict")
        feed_msg = _parse_proto_fields(kv[2][0])
        ltpc_bytes = None
        mff_msg = None
        first_msg = None
        if 1 in feed_msg:
            ltpc_bytes = feed_msg[1][0]
        elif 2 in feed_msg:
            ff_msg = _parse_proto_fields(feed_msg[2][0])
            if 1 in ff_msg:
                mff_msg = _parse_proto_fields(ff_msg[1][0])
                ltpc_bytes = (mff_msg.get(1) or [None])[0]
            elif 2 in ff_msg:
                iff_msg = _parse_proto_fields(ff_msg[2][0])
                ltpc_bytes = (iff_msg.get(1) or [None])[0]
        elif 3 in feed_msg:
            first_msg = _parse_proto_fields(feed_msg[3][0])
            ltpc_bytes = (first_msg.get(1) or [None])[0]

        tick = {"instrument_key": ikey, "ltp": 0.0, "ltt_ms": 0, "ltq": 0, "cp": 0.0,
                "bid_price": 0.0, "ask_price": 0.0, "bid_qty": 0, "ask_qty": 0,
                "atp": 0.0, "oi": 0.0, "volume": 0, "delta": 0.0, "theta": 0.0, "iv": 0.0}
        if isinstance(ltpc_bytes, bytes):
            lf = _parse_proto_fields(ltpc_bytes)
            if 1 in lf: tick["ltp"] = _as_double(lf[1][0]) or 0.0
            if 2 in lf and isinstance(lf[2][0], int): tick["ltt_ms"] = int(lf[2][0])
            if 3 in lf and isinstance(lf[3][0], int): tick["ltq"] = int(lf[3][0])
            if 4 in lf: tick["cp"] = _as_double(lf[4][0]) or 0.0

        quote_msg = None
        greeks_msg = None
        if mff_msg is not None:
            if 2 in mff_msg and isinstance(mff_msg[2][0], bytes):
                ml = _parse_proto_fields(mff_msg[2][0])
                quote_msg = (ml.get(1) or [None])[0]
            greeks_msg = (mff_msg.get(3) or [None])[0]
            if 5 in mff_msg: tick["atp"] = _as_double(mff_msg[5][0]) or 0.0
            if 6 in mff_msg and isinstance(mff_msg[6][0], int): tick["volume"] = int(mff_msg[6][0])
            if 7 in mff_msg: tick["oi"] = _as_double(mff_msg[7][0]) or 0.0
            if 8 in mff_msg: tick["iv"] = _as_double(mff_msg[8][0]) or 0.0
        elif first_msg is not None:
            quote_msg = (first_msg.get(2) or [None])[0]
            greeks_msg = (first_msg.get(3) or [None])[0]
            if 4 in first_msg and isinstance(first_msg[4][0], int): tick["volume"] = int(first_msg[4][0])
            if 5 in first_msg: tick["oi"] = _as_double(first_msg[5][0]) or 0.0
            if 6 in first_msg: tick["iv"] = _as_double(first_msg[6][0]) or 0.0
        if isinstance(quote_msg, bytes):
            q = _parse_proto_fields(quote_msg)
            if 1 in q and isinstance(q[1][0], int): tick["bid_qty"] = int(q[1][0])
            if 2 in q: tick["bid_price"] = _as_double(q[2][0]) or 0.0
            if 3 in q and isinstance(q[3][0], int): tick["ask_qty"] = int(q[3][0])
            if 4 in q: tick["ask_price"] = _as_double(q[4][0]) or 0.0
        if isinstance(greeks_msg, bytes):
            g = _parse_proto_fields(greeks_msg)
            if 1 in g: tick["delta"] = _as_double(g[1][0]) or 0.0
            if 2 in g: tick["theta"] = _as_double(g[2][0]) or 0.0
        out[ikey] = tick
    return out


# ------------------------------------------------------------------------------
# Upstox Market Data Feed V3 Live WebSocket Streamer
# ------------------------------------------------------------------------------
class UpstoxWebSocketV3Manager:
    """Read-only WebSocket V3 client with fresh authorization on reconnect."""
    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._ws_app = None
        self._stop_event = threading.Event()
        self._status = "DISCONNECTED"
        self._last_error = ""
        self._ticks_received = 0
        self._last_tick_utc = None
        self._latest_ticks = {}
        self._subscribed_keys = []
        self._on_tick_callback = None

    def status_snapshot(self):
        with self._lock:
            return {"status": self._status, "last_error": self._last_error,
                    "ticks_received": self._ticks_received, "last_tick_utc": self._last_tick_utc,
                    "subscribed_keys": list(self._subscribed_keys),
                    "instruments_live": len(self._latest_ticks)}

    def get_latest_ticks(self):
        with self._lock:
            return {k: dict(v) for k, v in self._latest_ticks.items()}

    def start(self, access_token, instrument_keys, mode="full", on_tick=None):
        self.stop()
        keys = list(dict.fromkeys(k.strip() for k in instrument_keys if k and k.strip()))
        if not keys:
            raise ValueError("At least one instrument key is required.")
        try:
            import websocket
        except ImportError as exc:
            raise RuntimeError("Install websocket-client before starting WebSocket V3.") from exc
        self._stop_event.clear()
        self._on_tick_callback = on_tick
        with self._lock:
            self._status, self._last_error = "CONNECTING", ""
            self._subscribed_keys = keys

        def _runner():
            delay = 1.0
            while not self._stop_event.is_set():
                try:
                    auth = ReadOnlyUpstox(access_token).get("/v3/feed/market-data-feed/authorize")
                    wss_url = (auth.get("data") or {}).get("authorized_redirect_uri")
                    if not wss_url or not str(wss_url).startswith("wss://"):
                        raise RuntimeError("Invalid V3 authorized_redirect_uri.")
                    def _on_open(ws):
                        with self._lock:
                            self._status, self._last_error = "CONNECTED_STREAMING", ""
                        msg = {"guid": uuid.uuid4().hex, "method": "sub",
                               "data": {"mode": mode, "instrumentKeys": keys}}
                        ws.send(json.dumps(msg).encode("utf-8"))
                    def _on_message(ws, message):
                        try:
                            decoded = decode_upstox_v3_frame(message)
                            if not decoded:
                                return
                            received = pd.Timestamp.now(tz="UTC").isoformat()
                            with self._lock:
                                for ikey, tick in decoded.items():
                                    tick["received_utc"] = received
                                    self._latest_ticks[ikey] = tick
                                    self._ticks_received += 1
                                self._last_tick_utc = received
                            if self._on_tick_callback:
                                for tick in decoded.values():
                                    self._on_tick_callback(dict(tick))
                        except Exception as exc:
                            with self._lock:
                                self._last_error = f"Decode error: {str(exc)[:160]}"
                    def _on_error(ws, error):
                        with self._lock:
                            self._last_error = str(error)[:180]
                            if not self._stop_event.is_set():
                                self._status = "ERROR"
                    def _on_close(ws, code, message):
                        with self._lock:
                            self._status = "STOPPED" if self._stop_event.is_set() else f"RECONNECTING ({code})"
                    app = websocket.WebSocketApp(wss_url, on_open=_on_open, on_message=_on_message,
                                                 on_error=_on_error, on_close=_on_close)
                    self._ws_app = app
                    app.run_forever(ping_interval=20, ping_timeout=10,
                                    sslopt={"cert_reqs": ssl.CERT_REQUIRED, "check_hostname": True})
                    delay = 1.0
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)[:180]
                        self._status = "RECONNECTING"
                if not self._stop_event.is_set():
                    self._stop_event.wait(delay)
                    delay = min(delay * 2.0, 30.0)
            with self._lock:
                self._status = "STOPPED"

        self._thread = threading.Thread(target=_runner, name="upstox-ws-v3", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        app = self._ws_app
        if app is not None:
            try: app.close()
            except Exception: pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            self._status = "STOPPED"


# ------------------------------------------------------------------------------
# Telegram Notification Helper
# ------------------------------------------------------------------------------
def send_telegram_alert(bot_token: str, chat_id: str, message: str) -> tuple[bool, str]:
    if not bot_token or not chat_id:
        return False, "Telegram credentials not configured"
    try:
        url = f"https://api.telegram.org/bot{bot_token.strip()}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": str(chat_id).strip(), "text": message, "parse_mode": "Markdown"},
            timeout=8,
        )
        return (True, "Sent") if resp.status_code == 200 else (False, f"HTTP {resp.status_code}")
    except Exception as exc:
        return False, str(exc)[:80]


def validate_tick_freshness(tick: Optional[dict], max_age_seconds: int = 15) -> tuple[bool, str]:
    if not isinstance(tick, dict):
        return False, "No WebSocket tick received."
    received = pd.to_datetime(tick.get("received_utc"), utc=True, errors="coerce")
    if pd.isna(received):
        return False, "Tick receive timestamp missing."
    age = (pd.Timestamp.now(tz="UTC") - received).total_seconds()
    if age < -2 or age > int(max_age_seconds):
        return False, f"Tick stale/future: age={age:.1f}s."
    if not finite(tick.get("ltp")) or float(tick.get("ltp")) <= 0:
        return False, "Tick LTP invalid."
    return True, f"Fresh ({age:.1f}s)"
