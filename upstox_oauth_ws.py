"""
upstox_oauth_ws.py — Upstox V2/V3 Read-Only REST Client, OAuth 2.0 Login/Token Lifecycle,
and Market Data Feed V3 WebSocket Live Streamer (with pure-Python Protobuf wire + JSON decoder).
"""
from __future__ import annotations

import json
import re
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
    Decodes an Upstox V3 WebSocket frame (either JSON string or binary Protobuf FeedResponse)
    into a normalized dict keyed by instrument_key:
    {instrument_key: {ltp, ltt_ms, ltq, cp, bid_price, ask_price, bid_qty, ask_qty, oi, volume, delta, iv}}
    """
    out: dict[str, dict] = {}
    if isinstance(frame, str):
        payload = json.loads(frame)
        feeds = payload.get("feeds") or {}
        for ikey, node in feeds.items():
            if not isinstance(node, dict):
                continue
            ltpc = node.get("ltpc") or ((node.get("fullFeed") or {}).get("marketFF") or {}).get("ltpc") or ((node.get("fullFeed") or {}).get("indexFF") or {}).get("ltpc") or {}
            mff = (node.get("fullFeed") or {}).get("marketFF") or {}
            depth_quotes = ((mff.get("marketLevel") or {}).get("bidAskQuote")) or []
            top_q = depth_quotes[0] if depth_quotes else {}
            greeks = mff.get("optionGreeks") or {}
            out[ikey] = {
                "instrument_key": ikey,
                "ltp": float(ltpc.get("ltp") or 0.0),
                "ltt_ms": int(ltpc.get("ltt") or 0),
                "ltq": int(ltpc.get("ltq") or 0),
                "cp": float(ltpc.get("cp") or 0.0),
                "bid_price": float(top_q.get("bidP") or 0.0),
                "ask_price": float(top_q.get("askP") or 0.0),
                "bid_qty": int(top_q.get("bidQ") or 0),
                "ask_qty": int(top_q.get("askQ") or 0),
                "atp": float(mff.get("atp") or 0.0),
                "oi": float(mff.get("oi") or 0.0),
                "volume": int(mff.get("vtt") or 0),
                "delta": float(greeks.get("delta") or 0.0),
                "iv": float(mff.get("iv") or 0.0),
            }
        return out

    if not isinstance(frame, (bytes, bytearray)) or not frame:
        return out

    # Binary Protobuf wire decoding of FeedResponse (field 2 = map<string, Feed> entries)
    top = _parse_proto_fields(bytes(frame))
    for entry_bytes in top.get(2, []):
        if not isinstance(entry_bytes, bytes):
            continue
        kv = _parse_proto_fields(entry_bytes)
        if 1 not in kv or 2 not in kv:
            continue
        ikey = kv[1][0].decode("utf-8", errors="ignore")
        feed_msg = _parse_proto_fields(kv[2][0])

        ltpc_bytes = None
        mff_msg = None
        if 1 in feed_msg:  # Feed.ltpc
            ltpc_bytes = feed_msg[1][0]
        elif 2 in feed_msg:  # Feed.fullFeed
            ff_msg = _parse_proto_fields(feed_msg[2][0])
            if 1 in ff_msg:  # FullFeed.marketFF
                mff_msg = _parse_proto_fields(ff_msg[1][0])
                ltpc_bytes = (mff_msg.get(1) or [None])[0]
            elif 2 in ff_msg:  # FullFeed.indexFF
                iff_msg = _parse_proto_fields(ff_msg[2][0])
                ltpc_bytes = (iff_msg.get(1) or [None])[0]

        tick: dict[str, Any] = {
            "instrument_key": ikey,
            "ltp": 0.0,
            "ltt_ms": 0,
            "ltq": 0,
            "cp": 0.0,
            "bid_price": 0.0,
            "ask_price": 0.0,
            "bid_qty": 0,
            "ask_qty": 0,
            "atp": 0.0,
            "oi": 0.0,
            "volume": 0,
            "delta": 0.0,
            "iv": 0.0,
        }
        if isinstance(ltpc_bytes, bytes):
            lf = _parse_proto_fields(ltpc_bytes)
            if 1 in lf:
                tick["ltp"] = _as_double(lf[1][0]) or 0.0
            if 2 in lf and isinstance(lf[2][0], int):
                tick["ltt_ms"] = int(lf[2][0])
            if 3 in lf and isinstance(lf[3][0], int):
                tick["ltq"] = int(lf[3][0])
            if 4 in lf:
                tick["cp"] = _as_double(lf[4][0]) or 0.0

        if mff_msg is not None:
            # MarketFullFeed: 2=marketLevel, 3=optionGreeks, 5=oi, 7=iv, 8=vtt
            if 2 in mff_msg and isinstance(mff_msg[2][0], bytes):
                ml = _parse_proto_fields(mff_msg[2][0])
                if 1 in ml and isinstance(ml[1][0], bytes):
                    q0 = _parse_proto_fields(ml[1][0])
                    if 1 in q0 and isinstance(q0[1][0], int):
                        tick["bid_qty"] = int(q0[1][0])
                    if 2 in q0:
                        tick["bid_price"] = _as_double(q0[2][0]) or 0.0
                    if 4 in q0 and isinstance(q0[4][0], int):
                        tick["ask_qty"] = int(q0[4][0])
                    if 5 in q0:
                        tick["ask_price"] = _as_double(q0[5][0]) or 0.0
            if 3 in mff_msg and isinstance(mff_msg[3][0], bytes):
                og = _parse_proto_fields(mff_msg[3][0])
                if 1 in og:
                    tick["delta"] = _as_double(og[1][0]) or 0.0
            if 4 in mff_msg:
                tick["atp"] = _as_double(mff_msg[4][0]) or 0.0
            if 5 in mff_msg:
                tick["oi"] = _as_double(mff_msg[5][0]) or 0.0
            if 7 in mff_msg:
                tick["iv"] = _as_double(mff_msg[7][0]) or 0.0
            if 8 in mff_msg and isinstance(mff_msg[8][0], int):
                tick["volume"] = int(mff_msg[8][0])

        out[ikey] = tick
    return out


# ------------------------------------------------------------------------------
# Upstox Market Data Feed V3 Live WebSocket Streamer
# ------------------------------------------------------------------------------
class UpstoxWebSocketV3Manager:
    """
    Thread-safe live WebSocket V3 manager for Upstox Market Data Feed V3.
    Fetches one-time authorized wss:// redirect URI, subscribes in 'full' mode,
    decodes ticks in real time, and exposes latest quotes & tick counts to Streamlit.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._ws_app: Any = None
        self._stop_event = threading.Event()
        self._status = "DISCONNECTED"
        self._last_error = ""
        self._ticks_received = 0
        self._last_tick_utc: Optional[str] = None
        self._latest_ticks: dict[str, dict] = {}
        self._subscribed_keys: list[str] = []
        self._on_tick_callback: Optional[Callable[[dict], None]] = None

    def status_snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self._status,
                "last_error": self._last_error,
                "ticks_received": self._ticks_received,
                "last_tick_utc": self._last_tick_utc,
                "subscribed_keys": list(self._subscribed_keys),
                "instruments_live": len(self._latest_ticks),
            }

    def get_latest_ticks(self) -> dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._latest_ticks.items()}

    def start(
        self,
        access_token: str,
        instrument_keys: list[str],
        mode: str = "full",
        on_tick: Optional[Callable[[dict], None]] = None,
    ):
        self.stop()
        keys = [k.strip() for k in instrument_keys if k and k.strip()]
        if not keys:
            raise ValueError("At least one instrument key is required for WebSocket V3.")

        try:
            import websocket  # websocket-client
        except ImportError as exc:
            raise RuntimeError("websocket-client package is not installed. Run: pip install websocket-client") from exc

        client = ReadOnlyUpstox(access_token)
        auth_payload = client.get("/v3/feed/market-data-feed/authorize")
        wss_url = ((auth_payload.get("data") or {}).get("authorized_redirect_uri")) or ((auth_payload.get("data") or {}).get("authorizedRedirectUri"))
        if not wss_url or not str(wss_url).startswith("wss://"):
            raise RuntimeError("Upstox V3 authorize did not return a valid wss:// URL.")

        self._stop_event.clear()
        self._on_tick_callback = on_tick
        with self._lock:
            self._status = "CONNECTING"
            self._last_error = ""
            self._subscribed_keys = keys

        def _on_open(ws):
            with self._lock:
                self._status = "CONNECTED_STREAMING"
            sub_msg = {
                "guid": uuid.uuid4().hex[:20],
                "method": "sub",
                "data": {"mode": mode, "instrumentKeys": keys},
            }
            ws.send(json.dumps(sub_msg).encode("utf-8"))

        def _on_message(ws, message):
            try:
                decoded = decode_upstox_v3_frame(message)
                if not decoded:
                    return
                now_iso = pd.Timestamp.now(tz="UTC").isoformat()
                with self._lock:
                    for ikey, tick in decoded.items():
                        tick["received_utc"] = now_iso
                        self._latest_ticks[ikey] = tick
                        self._ticks_received += 1
                    self._last_tick_utc = now_iso
                if self._on_tick_callback is not None:
                    for tick in decoded.values():
                        self._on_tick_callback(tick)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Decode warning: {str(exc)[:120]}"

        def _on_error(ws, error):
            with self._lock:
                self._last_error = str(error)[:180]
                if self._status != "STOPPED":
                    self._status = "ERROR"

        def _on_close(ws, close_status_code, close_msg):
            with self._lock:
                if self._stop_event.is_set():
                    self._status = "STOPPED"
                else:
                    self._status = f"CLOSED ({close_status_code})"

        def _runner():
            ws_app = websocket.WebSocketApp(
                wss_url,
                on_open=_on_open,
                on_message=_on_message,
                on_error=_on_error,
                on_close=_on_close,
            )
            self._ws_app = ws_app
            ws_app.run_forever(ping_interval=20, ping_timeout=10, reconnect=5)

        self._thread = threading.Thread(target=_runner, name="upstox-ws-v3", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._ws_app is not None:
            try:
                self._ws_app.close()
            except Exception:
                pass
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
