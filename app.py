# ==============================================================================
# NIFTY INTRADAY TRADING SOFTWARE — V8.4 PERSONAL PRO (iPhone Edition)
# Auto-Trendlines | Demand & Supply Zones | 15-Indicator Matrix + Supertrend/BB
# NIFTY 50 + Custom NSE/BSE Scanner | Telegram Bot Alerts | 10s Fast Refresh
# Dual-Expiry | Bid-Ask Spread Guard | Auto Strike & SL/Target | Exact Brokerage
# ==============================================================================
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, time as dt_time
from io import BytesIO
from typing import Any, Optional
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ------------------------------------------------------------------------------
# 1. SAFETY INTERLOCKS (HARDCODED — NO REAL ORDERS)
# ------------------------------------------------------------------------------
IST = ZoneInfo("Asia/Kolkata")
LIVE_TRADING_ENABLED = False
REAL_ORDERS_ENABLED = False
PAPER_TRADING_ENABLED = True
assert LIVE_TRADING_ENABLED is False and REAL_ORDERS_ENABLED is False


@dataclass
class V84Config:
    underlying_key: str = "NSE_INDEX|Nifty 50"
    vix_key: str = "NSE_INDEX|India VIX"
    candle_interval: int = 5
    futures_interval: int = 1
    warmup_bars: int = 50
    adx_min_trend: float = 20.0
    vix_min: float = 9.0
    vix_max: float = 28.0
    max_spread_pct: float = 0.75
    max_trades_per_day: int = 3
    max_daily_loss_inr: float = 1500.0
    default_risk_per_trade_inr: float = 650.0
    max_open_positions: int = 1
    default_sl_pct: float = 12.0
    reward_risk_ratio: float = 2.0
    trail_trigger_pct: float = 15.0
    trail_step_pct: float = 10.0


CFG = V84Config()

NIFTY50_SYMBOLS = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "BHARTIARTL", "LT",
    "ITC", "SBIN", "AXISBANK", "KOTAKBANK", "HINDUNILVR", "BAJFINANCE",
    "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "TATAMOTORS", "NTPC",
    "M&M", "POWERGRID", "ASIANPAINT", "ADANIPORTS", "COALINDIA", "ONGC",
    "JSWSTEEL", "TATASTEEL", "BAJAJFINSV", "HINDALCO", "GRASIM", "NESTLEIND",
    "TECHM", "WIPRO", "HCLTECH", "DRREDDY", "CIPLA", "APOLLOHOSP", "SBILIFE",
    "HDFCLIFE", "BRITANNIA", "EICHERMOT", "HEROMOTOCO", "DIVISLAB", "BPCL",
    "INDUSINDBK", "TATACONSUM", "BEL", "TRENT", "SHRIRAMFIN", "ADANIENT"
]

PAPER_COLUMNS = [
    "trade_id", "entry_time_ist", "exit_time_ist", "expiry", "instrument_key",
    "option_type", "strike", "lot_size", "quantity", "entry_price",
    "stop_price", "target_price", "exit_price", "status", "gross_pnl",
    "estimated_charges", "slippage_cost", "net_pnl", "exit_reason", "notes"
]


# ------------------------------------------------------------------------------
# 2. CORE HELPERS & TELEGRAM ALERT ENGINE
# ------------------------------------------------------------------------------
def now_ist() -> datetime:
    return datetime.now(IST)


def finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def send_telegram_alert(bot_token: str, chat_id: str, message: str) -> tuple[bool, str]:
    if not bot_token or not chat_id:
        return False, "Telegram credentials missing"
    try:
        url = f"https://api.telegram.org/bot{bot_token.strip()}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": str(chat_id).strip(), "text": message, "parse_mode": "Markdown"},
            timeout=8
        )
        if resp.status_code == 200:
            return True, "Sent"
        return False, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)[:60]


def check_time_window(now_dt: datetime, strict_filter: bool = True) -> tuple[bool, str]:
    if not strict_filter:
        return True, "TIME_FILTER_BYPASSED"
    t = now_dt.time()
    if t < dt_time(9, 15) or t > dt_time(15, 30):
        return False, "MARKET_CLOSED"
    if dt_time(9, 15) <= t < dt_time(9, 25):
        return False, "NO_TRADE_OPENING_VOLATILITY (9:15-9:25)"
    if dt_time(15, 15) <= t <= dt_time(15, 30):
        return False, "NO_TRADE_CLOSING_SQUAREOFF (3:15-3:30)"
    return True, "TRADING_HOURS_OK"


def check_bid_ask_spread(bid: float, ask: float, max_spread_pct: float) -> tuple[bool, float, str]:
    b = float(bid) if finite(bid) else 0.0
    a = float(ask) if finite(ask) else 0.0
    if b == 0.0 and a == 0.0:
        return True, 0.0, "OFF_MARKET_LTP"
    if b <= 0.0 or a < b:
        return False, 999.0, "INVALID_OR_CROSSED_QUOTE"
    spread_pct = ((a - b) / ((a + b) / 2.0)) * 100.0
    if spread_pct > max_spread_pct:
        return False, round(spread_pct, 3), f"WIDE_SPREAD ({spread_pct:.2f}%)"
    return True, round(spread_pct, 3), "LIVE_SPREAD_OK"


# ------------------------------------------------------------------------------
# 3. READ-ONLY UPSTOX CLIENT, INSTRUMENT MASTER & BULK SCANNER
# ------------------------------------------------------------------------------
class UpstoxReadOnlyClient:
    BASE = "https://api.upstox.com"

    def __init__(self, access_token: str, timeout=(5, 20)):
        if not access_token or not str(access_token).strip():
            raise ValueError("Access token khaali hai.")
        self._token = str(access_token).strip()
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({
            "Accept": "application/json",
            "Authorization": f"Bearer {self._token}",
            "Api-Version": "2.0"
        })

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        resp = self._session.get(self.BASE + path, params=params or {}, timeout=self.timeout)
        if resp.status_code in {401, 403}:
            raise RuntimeError(f"Token invalid ya expired hai (HTTP {resp.status_code}).")
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or payload.get("status") == "error":
            raise RuntimeError(f"Upstox API Error: {str(payload)[:300]}")
        return payload


@st.cache_data(ttl=86400, show_spinner=False)
def load_upstox_instrument_master() -> pd.DataFrame:
    url = "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz"
    resp = requests.get(url, timeout=35)
    resp.raise_for_status()
    df = pd.read_json(BytesIO(resp.content), compression="gzip")
    keep = [c for c in ["segment", "instrument_type", "underlying_symbol", "trading_symbol", "name", "expiry", "instrument_key", "lot_size"] if c in df.columns]
    return df[keep].copy()


def resolve_nearest_nifty_future() -> dict:
    df = load_upstox_instrument_master()
    x = df[
        (df["segment"].astype(str) == "NSE_FO") &
        (df["instrument_type"].astype(str) == "FUT") &
        (df["underlying_symbol"].astype(str) == "NIFTY")
    ].copy()
    if pd.api.types.is_numeric_dtype(x["expiry"]):
        x["expiry_date"] = pd.to_datetime(x["expiry"], unit="ms", utc=True, errors="coerce").dt.date
    else:
        x["expiry_date"] = pd.to_datetime(x["expiry"], utc=True, errors="coerce").dt.date
    today = now_ist().date()
    x = x.dropna(subset=["expiry_date", "lot_size", "instrument_key"])
    x = x[(x["expiry_date"] >= today) & (pd.to_numeric(x["lot_size"], errors="coerce") > 0)].sort_values("expiry_date")
    if x.empty:
        raise ValueError("Koi active NIFTY Futures contract nahi milya.")
    row = x.iloc[0]
    return {
        "instrument_key": str(row["instrument_key"]).strip(),
        "trading_symbol": str(row["trading_symbol"]),
        "expiry": str(row["expiry_date"]),
        "lot_size": int(row["lot_size"])
    }


def scan_nse_bse_stocks(client: UpstoxReadOnlyClient, custom_symbols_text: str = "") -> dict:
    """Single bulk API call (<=500 keys) for NIFTY 50 + custom NSE/BSE symbols."""
    master = load_upstox_instrument_master()
    eq = master[master["segment"].isin(["NSE_EQ", "BSE_EQ"])].copy()
    eq["sym_upper"] = eq["trading_symbol"].astype(str).str.upper().str.strip()

    wanted = set(NIFTY50_SYMBOLS)
    custom_list = [s.strip().upper() for s in custom_symbols_text.split(",") if s.strip()]
    wanted.update(custom_list)

    nse_sub = eq[(eq["segment"] == "NSE_EQ") & (eq["sym_upper"].isin(wanted))].drop_duplicates("sym_upper")
    found_syms = set(nse_sub["sym_upper"])
    missing_syms = wanted - found_syms

    # Also check BSE_EQ for any custom symbol not matched on NSE
    if missing_syms:
        bse_sub = eq[(eq["segment"] == "BSE_EQ") & (eq["sym_upper"].isin(missing_syms))].drop_duplicates("sym_upper")
        sub = pd.concat([nse_sub, bse_sub], ignore_index=True)
    else:
        sub = nse_sub

    if sub.empty:
        return {"df": pd.DataFrame(), "advances": 0, "declines": 0, "breadth_bias": "NEUTRAL"}

    keys = sub["instrument_key"].astype(str).tolist()[:450]
    key_to_sym = dict(zip(sub["instrument_key"], sub["sym_upper"]))
    key_to_seg = dict(zip(sub["instrument_key"], sub["segment"]))

    payload = client.get("/v2/market-quote/quotes", {"instrument_key": ",".join(keys)})
    data = payload.get("data") or {}
    rows = []
    for k, node in data.items():
        if not isinstance(node, dict):
            continue
        ikey = node.get("instrument_token") or k
        sym = key_to_sym.get(ikey) or node.get("symbol") or k
        seg = key_to_seg.get(ikey, "NSE_EQ")
        ltp = float(node.get("last_price") or 0)
        ohlc = node.get("ohlc") or {}
        prev_c = float(ohlc.get("close") or 0)
        high_p = float(ohlc.get("high") or ltp)
        low_p = float(ohlc.get("low") or ltp)
        vol = int(node.get("volume") or 0)
        if ltp <= 0 or prev_c <= 0:
            continue
        chg_pct = ((ltp - prev_c) / prev_c) * 100.0
        rng = (high_p - low_p)
        pos_in_rng = ((ltp - low_p) / rng) if rng > 0 else 0.5
        if chg_pct >= 1.2 and pos_in_rng >= 0.75:
            status = "STRONG_BREAKOUT"
        elif chg_pct > 0:
            status = "BULLISH"
        elif chg_pct <= -1.2 and pos_in_rng <= 0.25:
            status = "STRONG_BREAKDOWN"
        else:
            status = "BEARISH"
        rows.append({
            "Symbol": sym,
            "Exch": seg.replace("_EQ", ""),
            "LTP": round(ltp, 2),
            "Chg_%": round(chg_pct, 2),
            "Volume": vol,
            "Signal": status,
            "Is_Nifty50": sym in NIFTY50_SYMBOLS
        })

    scan_df = pd.DataFrame(rows)
    if scan_df.empty:
        return {"df": pd.DataFrame(), "advances": 0, "declines": 0, "breadth_bias": "NEUTRAL"}

    scan_df = scan_df.sort_values("Chg_%", ascending=False).reset_index(drop=True)
    n50 = scan_df[scan_df["Is_Nifty50"]]
    adv = int((n50["Chg_%"] > 0).sum())
    dec = int((n50["Chg_%"] < 0).sum())
    if adv >= 30:
        b_bias = "STRONG_BULLISH"
    elif dec >= 30:
        b_bias = "STRONG_BEARISH"
    elif adv > dec:
        b_bias = "MILD_BULLISH"
    elif dec > adv:
        b_bias = "MILD_BEARISH"
    else:
        b_bias = "NEUTRAL"

    return {
        "df": scan_df.drop(columns=["Is_Nifty50"]),
        "advances": adv,
        "declines": dec,
        "breadth_bias": b_bias
    }


def fetch_exact_round_trip_charges(
    client: Optional[UpstoxReadOnlyClient],
    instrument_key: str,
    quantity: int,
    entry_price: float,
    exit_price: float
) -> tuple[float, str]:
    if client is None or not str(instrument_key).startswith("NSE_FO|"):
        return 45.0, "ESTIMATED_FALLBACK"
    try:
        b_pay = client.get("/v2/charges/brokerage", {
            "instrument_token": instrument_key, "quantity": int(quantity),
            "product": "I", "transaction_type": "BUY", "price": float(entry_price)
        }).get("data", {})
        s_pay = client.get("/v2/charges/brokerage", {
            "instrument_token": instrument_key, "quantity": int(quantity),
            "product": "I", "transaction_type": "SELL", "price": float(exit_price)
        }).get("data", {})
        b_tot = float((b_pay.get("charges") or b_pay).get("total", 0) or 0)
        s_tot = float((s_pay.get("charges") or s_pay).get("total", 0) or 0)
        total = round(b_tot + s_tot, 2)
        if total > 0:
            return total, "UPSTOX_EXACT_API"
    except Exception:
        pass
    return 45.0, "ESTIMATED_FALLBACK"


def parse_upstox_candles(payload: dict, instrument_key: str) -> pd.DataFrame:
    rows = (payload.get("data") or {}).get("candles", [])
    records = [{
        "timestamp": r[0], "open": r[1], "high": r[2], "low": r[3],
        "close": r[4], "volume": r[5], "oi": r[6] if len(r) > 6 else np.nan,
        "instrument_key": instrument_key
    } for r in rows if len(r) >= 6]
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"{instrument_key} layi koi candle data nahi milya.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    for c in ["open", "high", "low", "close", "volume", "oi"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    return df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def fetch_intraday_candles(client: UpstoxReadOnlyClient, instrument_key: str, interval: int) -> pd.DataFrame:
    encoded = quote(instrument_key, safe="")
    payload = client.get(f"/v3/historical-candle/intraday/{encoded}/minutes/{int(interval)}")
    return parse_upstox_candles(payload, instrument_key)


def fetch_india_vix(client: UpstoxReadOnlyClient) -> Optional[float]:
    try:
        df = fetch_intraday_candles(client, CFG.vix_key, 5)
        if not df.empty and finite(df.iloc[-1]["close"]):
            return round(float(df.iloc[-1]["close"]), 2)
    except Exception:
        pass
    return None


def filter_completed_candles(df: pd.DataFrame, interval_minutes: int) -> pd.DataFrame:
    asof = pd.Timestamp(now_ist()).tz_convert("UTC")
    end_ts = df["timestamp"] + pd.Timedelta(minutes=int(interval_minutes))
    return df.loc[end_ts <= asof].reset_index(drop=True)


# ------------------------------------------------------------------------------
# 4. 15-INDICATOR ENGINE + SUPERTREND + AUTO-TRENDLINES + DEMAND/SUPPLY ZONES
# ------------------------------------------------------------------------------
def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    hl2 = (df["high"] + df["low"]) / 2.0
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    n = len(df)
    upper = upper_basic.to_numpy(dtype=float).copy()
    lower = lower_basic.to_numpy(dtype=float).copy()
    close = df["close"].to_numpy(dtype=float)
    st_val = np.full(n, np.nan)
    st_dir = np.ones(n, dtype=int)  # 1 = Bullish, -1 = Bearish

    for i in range(1, n):
        if np.isnan(upper[i]) or np.isnan(lower[i]):
            continue
        if not np.isnan(upper[i - 1]):
            upper[i] = upper[i] if (upper[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        if not np.isnan(lower[i - 1]):
            lower[i] = lower[i] if (lower[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]

        prev_dir = st_dir[i - 1]
        if prev_dir == 1 and close[i] < lower[i]:
            st_dir[i] = -1
        elif prev_dir == -1 and close[i] > upper[i]:
            st_dir[i] = 1
        else:
            st_dir[i] = prev_dir

        st_val[i] = lower[i] if st_dir[i] == 1 else upper[i]

    return pd.Series(st_val, index=df.index), pd.Series(st_dir, index=df.index)


def add_indicators_v84(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    # 1-4: Moving Averages
    x["ema_9"] = x["close"].ewm(span=9, adjust=False).mean()
    x["ema_21"] = x["close"].ewm(span=21, adjust=False).mean()
    x["ema_50"] = x["close"].ewm(span=50, adjust=False).mean()
    x["sma_20"] = x["close"].rolling(20, min_periods=20).mean()

    # 5-6: Bollinger Bands (20, 2)
    bb_std = x["close"].rolling(20, min_periods=20).std()
    x["bb_upper"] = x["sma_20"] + 2.0 * bb_std
    x["bb_lower"] = x["sma_20"] - 2.0 * bb_std

    # 7: Daily-Reset IST VWAP
    ist_dates = x["timestamp"].dt.tz_convert(IST).dt.date
    typical = (x["high"] + x["low"] + x["close"]) / 3.0
    x["vwap"] = (typical * x["volume"]).groupby(ist_dates).cumsum() / x["volume"].groupby(ist_dates).cumsum().replace(0, np.nan)

    # 8: RSI-14
    delta = x["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain / loss.replace(0, np.nan))))

    # 9-10: MACD (12, 26, 9)
    fast = x["close"].ewm(span=12, adjust=False).mean()
    slow = x["close"].ewm(span=26, adjust=False).mean()
    x["macd"] = fast - slow
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()

    # 11-12: ATR-14 & ADX-14
    prev_c = x["close"].shift(1)
    tr = pd.concat([x["high"] - x["low"], (x["high"] - prev_c).abs(), (x["low"] - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["atr_14"] = atr
    up_m = x["high"].diff()
    dn_m = -x["low"].diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=x.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=x.index)
    p_di = 100.0 * (p_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan))
    m_di = 100.0 * (m_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan))
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)
    x["adx_14"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    # 13: Supertrend (10, 3)
    x["supertrend"], x["st_dir"] = compute_supertrend(x, 10, 3.0)

    # 14: Stochastic %K (14)
    low14 = x["low"].rolling(14, min_periods=14).min()
    high14 = x["high"].rolling(14, min_periods=14).max()
    x["stoch_k"] = 100.0 * ((x["close"] - low14) / (high14 - low14).replace(0, np.nan))

    # 15: CCI (20)
    tp_sma = typical.rolling(20, min_periods=20).mean()
    mad = typical.rolling(20, min_periods=20).apply(lambda s: np.abs(s - s.mean()).mean(), raw=True)
    x["cci_20"] = (typical - tp_sma) / (0.015 * mad.replace(0, np.nan))

    # Volume Ratio
    x["avg_volume_3_prev"] = x["volume"].shift(1).rolling(3, min_periods=3).mean()
    x["volume_ratio"] = x["volume"] / x["avg_volume_3_prev"].replace(0, np.nan)
    return x


def detect_zones_and_trendlines(df_plot: pd.DataFrame) -> dict:
    """Computes Demand/Supply Zones & Auto-Trendlines from recent swing pivots."""
    if len(df_plot) < 15:
        return {}
    x = df_plot.reset_index(drop=True)
    hi = x["high"].to_numpy()
    lo = x["low"].to_numpy()
    op = x["open"].to_numpy()
    cl = x["close"].to_numpy()

    # Supply Zone around highest recent swing peak
    s_idx = int(np.argmax(hi))
    supply_top = float(hi[s_idx])
    supply_bot = float(min(op[s_idx], cl[s_idx]))
    if supply_top - supply_bot < 5.0:
        supply_bot = supply_top - 12.0

    # Demand Zone around lowest recent swing trough
    d_idx = int(np.argmin(lo))
    demand_bot = float(lo[d_idx])
    demand_top = float(max(op[d_idx], cl[d_idx]))
    if demand_top - demand_bot < 5.0:
        demand_top = demand_bot + 12.0

    # Auto-Trendlines from swing highs and swing lows
    swing_highs = [i for i in range(2, len(x) - 2) if hi[i] >= max(hi[i-2:i+3])]
    swing_lows = [i for i in range(2, len(x) - 2) if lo[i] <= min(lo[i-2:i+3])]

    res_line = None
    if len(swing_highs) >= 2:
        i1, i2 = swing_highs[-2], swing_highs[-1]
        slope = (hi[i2] - hi[i1]) / max(1, (i2 - i1))
        y_end = hi[i2] + slope * (len(x) - 1 - i2)
        res_line = {"x0": x["time_ist"].iloc[i1], "y0": float(hi[i1]), "x1": x["time_ist"].iloc[-1], "y1": float(y_end)}

    sup_line = None
    if len(swing_lows) >= 2:
        i1, i2 = swing_lows[-2], swing_lows[-1]
        slope = (lo[i2] - lo[i1]) / max(1, (i2 - i1))
        y_end = lo[i2] + slope * (len(x) - 1 - i2)
        sup_line = {"x0": x["time_ist"].iloc[i1], "y0": float(lo[i1]), "x1": x["time_ist"].iloc[-1], "y1": float(y_end)}

    return {
        "supply": (round(supply_bot, 1), round(supply_top, 1)),
        "demand": (round(demand_bot, 1), round(demand_top, 1)),
        "res_line": res_line,
        "sup_line": sup_line
    }


def resample_futures_oi(df: pd.DataFrame, target_minutes: int = 5) -> pd.DataFrame:
    x = df.copy()
    x["futures_oi"] = pd.to_numeric(x["oi"], errors="coerce")
    x = x.dropna(subset=["futures_oi"]).set_index("timestamp").sort_index()
    agg = x.resample(f"{int(target_minutes)}min", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "futures_oi": "last", "instrument_key": "last"
    }).dropna(subset=["open", "close", "futures_oi"]).reset_index()
    agg["futures_oi_change"] = agg["futures_oi"].diff()
    agg["futures_oi_change_pct"] = agg["futures_oi"].pct_change(fill_method=None) * 100.0
    return agg


# ------------------------------------------------------------------------------
# 5. DUAL-EXPIRY OPTION CHAIN, 3+3 OI VOTE & AUTO STRIKE / SL / TARGET PICKER
# ------------------------------------------------------------------------------
def fetch_dual_option_expiries(client: UpstoxReadOnlyClient) -> dict:
    payload = client.get("/v2/option/contract", {"instrument_key": CFG.underlying_key})
    df = pd.DataFrame(payload.get("data", []))
    df["expiry_date"] = pd.to_datetime(df["expiry"], errors="coerce").dt.date
    df["lot_size"] = pd.to_numeric(df["lot_size"], errors="coerce")
    today = now_ist().date()
    df = df.dropna(subset=["expiry_date", "lot_size"])
    df = df[(df["expiry_date"] >= today) & (df["lot_size"] > 0)].sort_values("expiry_date")
    if df.empty:
        raise ValueError("Koi active NIFTY option expiry nahi mili.")

    cur_d = df["expiry_date"].min()
    cur_row = df[df["expiry_date"] == cur_d].iloc[0]
    current_meta = {"expiry": str(cur_d), "lot_size": int(cur_row["lot_size"])}

    later = df[df["expiry_date"] > cur_d]
    next_meta = None
    if not later.empty:
        nxt_d = later["expiry_date"].min()
        nxt_row = later[later["expiry_date"] == nxt_d].iloc[0]
        next_meta = {"expiry": str(nxt_d), "lot_size": int(nxt_row["lot_size"])}

    return {"current": current_meta, "next": next_meta}


def fetch_option_chain(client: UpstoxReadOnlyClient, expiry: str) -> pd.DataFrame:
    payload = client.get("/v2/option/chain", {
        "instrument_key": CFG.underlying_key,
        "expiry_date": expiry
    })
    rows = []
    for r in payload.get("data", []):
        for side, key in [("CE", "call_options"), ("PE", "put_options")]:
            opt = r.get(key) or {}
            md = opt.get("market_data") or {}
            rows.append({
                "expiry": expiry,
                "strike": r.get("strike_price", r.get("strike")),
                "option_type": side,
                "ltp": md.get("ltp"),
                "prev_close": md.get("close_price", md.get("cp")),
                "oi": md.get("oi"),
                "prev_oi": md.get("prev_oi"),
                "volume": md.get("volume"),
                "bid_price": md.get("bid_price"),
                "ask_price": md.get("ask_price"),
                "instrument_key": opt.get("instrument_key")
            })
    df = pd.DataFrame(rows)
    for c in ["strike", "ltp", "prev_close", "oi", "prev_oi", "volume", "bid_price", "ask_price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["oi_change"] = df["oi"] - df["prev_oi"]
    df["price_change"] = df["ltp"] - df["prev_close"]
    return df.dropna(subset=["strike", "oi"]).reset_index(drop=True)


def classify_oi_buildup(oi_chg: float, price_chg: float) -> str:
    if not finite(oi_chg) or not finite(price_chg):
        return "INSUFFICIENT_DATA"
    if oi_chg > 0 and price_chg > 0:
        return "LONG_BUILDUP"
    if oi_chg > 0 and price_chg < 0:
        return "SHORT_BUILDUP"
    if oi_chg < 0 and price_chg > 0:
        return "SHORT_COVERING"
    if oi_chg < 0 and price_chg < 0:
        return "LONG_UNWINDING"
    return "NEUTRAL"


def compute_3x3_oi_vote(chain: pd.DataFrame, spot: float, prev_chain: Optional[pd.DataFrame] = None) -> dict:
    strikes = sorted(chain["strike"].dropna().unique())
    if not strikes:
        return {"atm": None, "bullish_ce": 0, "bullish_pe": 0, "bearish_ce": 0, "bearish_pe": 0, "vote_bias": "NEUTRAL", "table": pd.DataFrame()}

    atm = float(min(strikes, key=lambda z: abs(z - spot)))
    ce_3 = chain[(chain["option_type"] == "CE") & (chain["strike"] >= atm)].sort_values("strike").head(3).copy()
    pe_3 = chain[(chain["option_type"] == "PE") & (chain["strike"] <= atm)].sort_values("strike", ascending=False).head(3).copy()
    six = pd.concat([ce_3, pe_3], ignore_index=True)

    use_prev_snap = False
    if prev_chain is not None and not prev_chain.empty:
        merged = six.merge(
            prev_chain[["strike", "option_type", "oi", "ltp"]],
            on=["strike", "option_type"], how="left", suffixes=("", "_snap")
        )
        if merged["oi_snap"].notna().all() and (merged["oi"] != merged["oi_snap"]).any():
            six["eval_oi_chg"] = merged["oi"] - merged["oi_snap"]
            six["eval_px_chg"] = merged["ltp"] - merged["ltp_snap"]
            use_prev_snap = True

    if not use_prev_snap:
        six["eval_oi_chg"] = six["oi_change"]
        six["eval_px_chg"] = six["price_change"]

    six["buildup"] = [classify_oi_buildup(o, p) for o, p in zip(six["eval_oi_chg"], six["eval_px_chg"])]
    ce_rows = six[six["option_type"] == "CE"]
    pe_rows = six[six["option_type"] == "PE"]

    bullish_ce = int(ce_rows["buildup"].isin(["LONG_BUILDUP", "SHORT_COVERING"]).sum())
    bullish_pe = int(pe_rows["buildup"].isin(["SHORT_BUILDUP", "LONG_UNWINDING"]).sum())
    bearish_ce = int(ce_rows["buildup"].isin(["SHORT_BUILDUP", "LONG_UNWINDING"]).sum())
    bearish_pe = int(pe_rows["buildup"].isin(["LONG_BUILDUP", "SHORT_COVERING"]).sum())

    if bullish_ce >= 2 and bullish_pe >= 2:
        vote_bias = "BULLISH"
    elif bearish_ce >= 2 and bearish_pe >= 2:
        vote_bias = "BEARISH"
    else:
        vote_bias = "MIXED"

    display_df = six[["option_type", "strike", "ltp", "eval_oi_chg", "eval_px_chg", "buildup"]].rename(columns={
        "option_type": "Side", "strike": "Strike", "ltp": "LTP",
        "eval_oi_chg": "OI_Chg", "eval_px_chg": "LTP_Chg", "buildup": "Position"
    })
    return {
        "atm": atm, "bullish_ce": bullish_ce, "bullish_pe": bullish_pe,
        "bearish_ce": bearish_ce, "bearish_pe": bearish_pe,
        "vote_bias": vote_bias, "table": display_df
    }


def option_chain_analytics(chain: pd.DataFrame, spot: float, band: int = 500) -> dict:
    band_df = chain[(chain["strike"] >= spot - band) & (chain["strike"] <= spot + band)]
    ce_oi = band_df.loc[band_df["option_type"] == "CE", "oi"].sum()
    pe_oi = band_df.loc[band_df["option_type"] == "PE", "oi"].sum()
    pcr = float(pe_oi / ce_oi) if ce_oi > 0 else None

    ce_by_strike = chain[chain["option_type"] == "CE"].groupby("strike")["oi"].sum()
    pe_by_strike = chain[chain["option_type"] == "PE"].groupby("strike")["oi"].sum()
    resistance = float(ce_by_strike.idxmax()) if not ce_by_strike.empty else None
    support = float(pe_by_strike.idxmax()) if not pe_by_strike.empty else None

    strikes = sorted(set(ce_by_strike.index).union(set(pe_by_strike.index)))
    max_pain = None
    if strikes:
        ce_idx = ce_by_strike.index.to_numpy()
        pe_idx = pe_by_strike.index.to_numpy()
        pain = {
            s: (np.maximum(s - ce_idx, 0) * ce_by_strike.values).sum() +
               (np.maximum(pe_idx - s, 0) * pe_by_strike.values).sum()
            for s in strikes
        }
        max_pain = float(min(pain, key=pain.get))

    return {
        "atm_pcr": round(pcr, 3) if pcr is not None else None,
        "resistance": resistance,
        "support": support,
        "max_pain": max_pain
    }


def auto_pick_strike_v84(
    chain: pd.DataFrame,
    spot: float,
    side: str,
    expiry: str,
    lot_size: int,
    risk_budget: float,
    max_spread_pct: float
) -> Optional[dict]:
    sub = chain[(chain["option_type"] == side) & (chain["ltp"] >= 20.0) & (chain["oi"] > 0)].copy()
    if sub.empty:
        return None
    if side == "CE":
        candidates = sub[(sub["strike"] >= spot - 50) & (sub["strike"] <= spot + 150)].copy()
    else:
        candidates = sub[(sub["strike"] <= spot + 50) & (sub["strike"] >= spot - 150)].copy()
    if candidates.empty:
        sub["dist"] = (sub["strike"] - spot).abs()
        candidates = sub.sort_values("dist").head(4).copy()

    candidates["dist"] = (candidates["strike"] - spot).abs()
    candidates = candidates.sort_values(["dist", "oi"], ascending=[True, False])

    for _, row in candidates.iterrows():
        sp_ok, sp_pct, sp_note = check_bid_ask_spread(row.get("bid_price"), row.get("ask_price"), max_spread_pct)
        if not sp_ok:
            continue
        ask = float(row["ask_price"]) if finite(row.get("ask_price")) and float(row["ask_price"]) > 0 else float(row["ltp"])
        if ask <= 0:
            continue
        sl_points = max(round(ask * (CFG.default_sl_pct / 100.0), 1), 4.0)
        risk_per_lot = sl_points * lot_size
        if risk_per_lot <= risk_budget:
            lots = max(1, int(risk_budget // risk_per_lot))
            stop_price = round(ask - sl_points, 2)
            target_price = round(ask + (sl_points * CFG.reward_risk_ratio), 2)
            return {
                "expiry": expiry, "option_type": side, "strike": float(row["strike"]),
                "instrument_key": str(row.get("instrument_key") or f"NIFTY_{expiry}_{int(row['strike'])}_{side}"),
                "lot_size": int(lot_size), "lots": int(lots), "quantity": int(lots * lot_size),
                "entry_price": round(ask, 2), "stop_price": stop_price, "target_price": target_price,
                "spread_pct": sp_pct, "spread_note": sp_note,
                "risk_inr": round(sl_points * lots * lot_size, 2),
                "reward_inr": round((target_price - ask) * lots * lot_size, 2)
            }
    return None


def evaluate_signal_v84(
    ind_df: pd.DataFrame,
    fut_5m: pd.DataFrame,
    analytics: dict,
    oi_vote: dict,
    vix: Optional[float],
    strict_time_filter: bool = True,
    require_oi_vote: bool = True
) -> dict:
    time_ok, time_reason = check_time_window(now_ist(), strict_filter=strict_time_filter)
    if not time_ok:
        return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": time_reason}

    if len(ind_df) < CFG.warmup_bars:
        return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": f"WARMUP ({len(ind_df)}/{CFG.warmup_bars})"}

    last = ind_df.iloc[-1]
    pcr = analytics.get("atm_pcr")
    adx = float(last["adx_14"]) if finite(last.get("adx_14")) else 0.0
    st_dir = int(last["st_dir"]) if finite(last.get("st_dir")) else 0
    fut_oi_chg = float(fut_5m.iloc[-1]["futures_oi_change"]) if not fut_5m.empty and finite(fut_5m.iloc[-1]["futures_oi_change"]) else 0.0

    if adx < CFG.adx_min_trend:
        return {"decision": "NO_TRADE", "bias": "SIDEWAYS", "reason": f"CHOPPY_MARKET (ADX {adx:.1f} < {CFG.adx_min_trend:.0f})"}

    if vix is not None and (vix < CFG.vix_min or vix > CFG.vix_max):
        return {"decision": "NO_TRADE", "bias": "VOLATILE_EXTREME", "reason": f"VIX_OUT_OF_RANGE ({vix})"}

    if pcr is None or not all(finite(last.get(k)) for k in ["ema_9", "ema_21", "rsi_14", "macd", "macd_signal", "vwap"]):
        return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": "INDICATORS_NOT_READY"}

    vote_bias = oi_vote.get("vote_bias", "MIXED")
    bull_oi_ok = (not require_oi_vote) or (vote_bias == "BULLISH")
    bear_oi_ok = (not require_oi_vote) or (vote_bias == "BEARISH")

    bullish = (
        last["ema_9"] > last["ema_21"]
        and last["close"] > last["vwap"]
        and st_dir == 1
        and last["macd"] > last["macd_signal"]
        and 50 <= last["rsi_14"] <= 70
        and pcr >= 1.05
        and fut_oi_chg > 0
        and bull_oi_ok
    )
    bearish = (
        last["ema_9"] < last["ema_21"]
        and last["close"] < last["vwap"]
        and st_dir == -1
        and last["macd"] < last["macd_signal"]
        and 30 <= last["rsi_14"] <= 50
        and pcr <= 0.95
        and fut_oi_chg > 0
        and bear_oi_ok
    )

    if bullish:
        return {"decision": "WATCH_CALL", "bias": "BULLISH", "reason": "ALL_V84_PRO_GATES_PASS"}
    if bearish:
        return {"decision": "WATCH_PUT", "bias": "BEARISH", "reason": "ALL_V84_PRO_GATES_PASS"}
    return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": f"NO_CONFLUENCE (OI Vote: {vote_bias})"}


# ------------------------------------------------------------------------------
# 6. GOOGLE SHEETS + PAPER LEDGER + TRAILING SL + TELEGRAM ALERTS
# ------------------------------------------------------------------------------
def get_gsheet_worksheet():
    creds_dict, sheet_url = None, None
    try:
        if "gcp_service_account" in st.secrets and "gsheet_url" in st.secrets:
            creds_dict = dict(st.secrets["gcp_service_account"])
            sheet_url = str(st.secrets["gsheet_url"])
    except Exception:
        pass
    if not creds_dict and st.session_state.get("gsheet_creds_json") and st.session_state.get("gsheet_url_input"):
        try:
            creds_dict = json.loads(st.session_state["gsheet_creds_json"])
            sheet_url = st.session_state["gsheet_url_input"].strip()
        except Exception:
            return None
    if not creds_dict or not sheet_url:
        return None
    try:
        import gspread
        from google.oauth2.service_account import Credentials
        scopes = ["https://www.googleapis.com/auth/spreadsheets", "https://www.googleapis.com/auth/drive"]
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        gc = gspread.authorize(creds)
        sh = gc.open_by_url(sheet_url)
        try:
            ws = sh.worksheet("Paper_Trades")
        except gspread.WorksheetNotFound:
            ws = sh.add_worksheet(title="Paper_Trades", rows=1000, cols=len(PAPER_COLUMNS))
            ws.append_row(PAPER_COLUMNS)
        return ws
    except Exception:
        return None


def save_ledger_everywhere(df: pd.DataFrame):
    st.session_state["paper_ledger"] = df
    ws = get_gsheet_worksheet()
    if ws is not None:
        try:
            clean = df.fillna("").astype(str)
            rows = [PAPER_COLUMNS] + clean.reindex(columns=PAPER_COLUMNS).values.tolist()
            ws.clear()
            ws.update(rows, value_input_option="USER_ENTERED")
            st.session_state["gsheet_sync_status"] = f"Synced @ {now_ist().strftime('%H:%M:%S')}"
        except Exception as e:
            st.session_state["gsheet_sync_status"] = f"Sync Error: {str(e)[:60]}"


def load_initial_ledger() -> pd.DataFrame:
    ws = get_gsheet_worksheet()
    if ws is not None:
        try:
            records = ws.get_all_records()
            if records:
                df = pd.DataFrame(records)
                for col in PAPER_COLUMNS:
                    if col not in df.columns:
                        df[col] = np.nan
                for num_col in ["strike", "lot_size", "quantity", "entry_price", "stop_price", "target_price", "exit_price", "gross_pnl", "estimated_charges", "slippage_cost", "net_pnl"]:
                    df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
                st.session_state["gsheet_sync_status"] = "Loaded from Google Sheets"
                return df[PAPER_COLUMNS].copy()
        except Exception:
            pass
    return pd.DataFrame(columns=PAPER_COLUMNS)


def init_session_state():
    if "paper_ledger" not in st.session_state:
        st.session_state["paper_ledger"] = load_initial_ledger()
    if "market_data" not in st.session_state:
        st.session_state["market_data"] = None
    if "prev_chain" not in st.session_state:
        st.session_state["prev_chain"] = None
    if "live_pnl_summary" not in st.session_state:
        st.session_state["live_pnl_summary"] = []
    if "last_tg_key" not in st.session_state:
        st.session_state["last_tg_key"] = ""


def open_paper_trade(
    expiry: str, opt_type: str, strike: float, lot_size: int,
    entry: float, stop: float, target: float, risk_budget: float,
    instrument_key: str = "", notes: str = ""
) -> str:
    ledger = st.session_state["paper_ledger"]
    today_str = now_ist().date().isoformat()
    today_rows = ledger[ledger["entry_time_ist"].astype(str).str.startswith(today_str)]
    open_count = int((ledger["status"] == "OPEN").sum())
    realized_pnl = float(pd.to_numeric(today_rows.loc[today_rows["status"] == "CLOSED", "net_pnl"], errors="coerce").fillna(0).sum())

    if len(today_rows) >= CFG.max_trades_per_day:
        raise ValueError(f"Daily Max Trades limit ({CFG.max_trades_per_day}) poori ho chuki hai.")
    if open_count >= CFG.max_open_positions:
        raise ValueError("Pehlan hi 1 OPEN paper trade chal reha hai.")
    if realized_pnl <= -CFG.max_daily_loss_inr:
        raise ValueError(f"Daily Loss Limit (₹{CFG.max_daily_loss_inr}) hit ho gayi hai.")
    if stop >= entry or target <= entry:
        raise ValueError("Stop Entry ton thalle te Target Entry ton uppar hona chahida hai.")

    risk_per_lot = (entry - stop) * lot_size
    lots = int(risk_budget // risk_per_lot) if risk_per_lot > 0 else 0
    if lots < 1:
        raise ValueError(f"1 lot da risk ₹{risk_per_lot:.0f} hai jo ₹{risk_budget:.0f} limit ton zyada hai.")

    qty = lots * lot_size
    tid = "PAPER-" + stable_hash([time.time_ns(), strike, opt_type])
    ikey = instrument_key if instrument_key else f"NIFTY_{expiry}_{int(strike)}_{opt_type}"
    row = {c: np.nan for c in PAPER_COLUMNS}
    row.update({
        "trade_id": tid, "entry_time_ist": now_ist().isoformat(), "expiry": expiry,
        "instrument_key": ikey, "option_type": opt_type, "strike": float(strike),
        "lot_size": int(lot_size), "quantity": int(qty), "entry_price": float(entry),
        "stop_price": float(stop), "target_price": float(target), "status": "OPEN", "notes": notes
    })
    updated = pd.concat([ledger, pd.DataFrame([row])], ignore_index=True)
    save_ledger_everywhere(updated)
    return tid


def close_paper_trade(
    trade_id: str, exit_price: float,
    client: Optional[UpstoxReadOnlyClient] = None,
    reason: str = "MANUAL_EXIT",
    tg_token: str = "", tg_chat: str = ""
):
    ledger = st.session_state["paper_ledger"]
    mask = (ledger["trade_id"] == trade_id) & (ledger["status"] == "OPEN")
    if not mask.any():
        raise ValueError("Open trade nahi milya.")
    idx = ledger.index[mask][0]
    entry = float(ledger.at[idx, "entry_price"])
    qty = int(ledger.at[idx, "quantity"])
    ikey = str(ledger.at[idx, "instrument_key"])
    strike = int(ledger.at[idx, "strike"])
    side = str(ledger.at[idx, "option_type"])

    charges, charge_src = fetch_exact_round_trip_charges(client, ikey, qty, entry, float(exit_price))
    gross = (float(exit_price) - entry) * qty
    net = round(gross - charges, 2)
    ledger.at[idx, "exit_price"] = float(exit_price)
    ledger.at[idx, "exit_time_ist"] = now_ist().isoformat()
    ledger.at[idx, "gross_pnl"] = round(gross, 2)
    ledger.at[idx, "estimated_charges"] = charges
    ledger.at[idx, "slippage_cost"] = 0.0
    ledger.at[idx, "net_pnl"] = net
    ledger.at[idx, "status"] = "CLOSED"
    ledger.at[idx, "exit_reason"] = reason
    old_note = "" if pd.isna(ledger.at[idx, "notes"]) else str(ledger.at[idx, "notes"])
    ledger.at[idx, "notes"] = f"{old_note} | {charge_src}".strip(" |")
    save_ledger_everywhere(ledger)

    if tg_token and tg_chat:
        send_telegram_alert(
            tg_token, tg_chat,
            f"🔔 *NIFTY Paper Trade Closed*\nContract: `{strike} {side}`\nReason: `{reason}`\nExit: `₹{exit_price:.2f}`\nNet P&L: `₹{net:+,.2f}`"
        )


def sync_open_paper_trades(
    chain: pd.DataFrame,
    client: Optional[UpstoxReadOnlyClient] = None,
    tg_token: str = "",
    tg_chat: str = ""
) -> list[dict]:
    ledger = st.session_state["paper_ledger"]
    if ledger.empty or chain is None or chain.empty:
        return []

    live_summary = []
    modified = False
    open_indices = ledger.index[ledger["status"] == "OPEN"].tolist()
    for idx in open_indices:
        trade = ledger.loc[idx]
        match = chain[
            (chain["strike"] == float(trade["strike"])) &
            (chain["option_type"] == str(trade["option_type"]).upper())
        ]
        if match.empty:
            continue

        row = match.iloc[0]
        bid = float(row["bid_price"]) if finite(row.get("bid_price")) and float(row["bid_price"]) > 0 else float(row["ltp"])
        if not finite(bid) or bid <= 0:
            continue

        entry = float(trade["entry_price"])
        stop = float(trade["stop_price"])
        target = float(trade["target_price"])
        qty = int(trade["quantity"])
        pnl = (bid - entry) * qty
        profit_pct = ((bid - entry) / entry) * 100.0

        trailed = False
        if profit_pct >= CFG.trail_trigger_pct:
            new_stop = round(bid * (1.0 - CFG.trail_step_pct / 100.0), 2)
            if new_stop > stop:
                ledger.at[idx, "stop_price"] = new_stop
                stop = new_stop
                trailed = True
                modified = True
                if tg_token and tg_chat:
                    send_telegram_alert(
                        tg_token, tg_chat,
                        f"🔄 *Trailing SL Updated*\nContract: `{int(trade['strike'])} {trade['option_type']}`\nNew SL: `₹{new_stop}` | Live P&L: `₹{pnl:+,.2f}`"
                    )

        if bid <= stop:
            close_paper_trade(str(trade["trade_id"]), bid, client=client, reason="AUTO_PAPER_SL", tg_token=tg_token, tg_chat=tg_chat)
            st.toast(f"SL Hit: {trade['trade_id']} closed @ ₹{bid:.2f}", icon="🛑")
        elif bid >= target:
            close_paper_trade(str(trade["trade_id"]), bid, client=client, reason="AUTO_PAPER_TARGET", tg_token=tg_token, tg_chat=tg_chat)
            st.toast(f"Target Hit: {trade['trade_id']} closed @ ₹{bid:.2f}", icon="🎯")
        else:
            live_summary.append({
                "trade_id": trade["trade_id"],
                "contract": f"{int(trade['strike'])} {trade['option_type']}",
                "entry": entry,
                "live_bid": bid,
                "stop": stop,
                "target": target,
                "live_pnl": round(pnl, 2),
                "trailed": trailed
            })
    if modified:
        save_ledger_everywhere(ledger)
    return live_summary


def fetch_and_update_market_data(
    token: str,
    risk_budget: float,
    max_spread_pct: float,
    strict_time_filter: bool,
    require_oi_vote: bool,
    custom_stocks: str,
    tg_token: str,
    tg_chat: str
):
    client = UpstoxReadOnlyClient(token)
    fut_meta = resolve_nearest_nifty_future()
    exp_both = fetch_dual_option_expiries(client)
    exp_cur = exp_both["current"]
    exp_nxt = exp_both["next"]
    vix_val = fetch_india_vix(client)

    spot_raw = fetch_intraday_candles(client, CFG.underlying_key, CFG.candle_interval)
    spot_5m = add_indicators_v84(filter_completed_candles(spot_raw, CFG.candle_interval))

    fut_raw = fetch_intraday_candles(client, fut_meta["instrument_key"], CFG.futures_interval)
    fut_5m = resample_futures_oi(filter_completed_candles(fut_raw, CFG.futures_interval), target_minutes=CFG.candle_interval)

    chain_cur = fetch_option_chain(client, exp_cur["expiry"])
    spot_ltp = float(spot_5m.iloc[-1]["close"])
    analytics_cur = option_chain_analytics(chain_cur, spot_ltp)

    chain_nxt = pd.DataFrame()
    analytics_nxt = None
    if exp_nxt is not None:
        try:
            chain_nxt = fetch_option_chain(client, exp_nxt["expiry"])
            analytics_nxt = option_chain_analytics(chain_nxt, spot_ltp)
        except Exception:
            pass

    oi_vote = compute_3x3_oi_vote(chain_cur, spot_ltp, prev_chain=st.session_state.get("prev_chain"))
    st.session_state["prev_chain"] = chain_cur.copy()

    # Scan NIFTY 50 + Custom NSE/BSE stocks in 1 bulk call
    try:
        scanner_data = scan_nse_bse_stocks(client, custom_stocks)
    except Exception:
        scanner_data = {"df": pd.DataFrame(), "advances": 0, "declines": 0, "breadth_bias": "UNAVAILABLE"}

    signal = evaluate_signal_v84(
        spot_5m, fut_5m, analytics_cur, oi_vote, vix_val,
        strict_time_filter=strict_time_filter,
        require_oi_vote=require_oi_vote
    )

    auto_pick = None
    if signal["decision"] == "WATCH_CALL":
        auto_pick = auto_pick_strike_v84(chain_cur, spot_ltp, "CE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)
    elif signal["decision"] == "WATCH_PUT":
        auto_pick = auto_pick_strike_v84(chain_cur, spot_ltp, "PE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)

    # Send Telegram Alert on New Actionable Signal (Deduplicated)
    if auto_pick is not None and tg_token and tg_chat:
        sig_key = f"{signal['decision']}_{int(auto_pick['strike'])}_{now_ist().strftime('%Y%m%d_%H')}"
        if st.session_state.get("last_tg_key") != sig_key:
            msg = (
                f"🚀 *NIFTY V8.4 PRO SIGNAL*\n"
                f"Action: *Buy {int(auto_pick['strike'])} {auto_pick['option_type']}*\n"
                f"Entry: `₹{auto_pick['entry_price']}` | SL: `₹{auto_pick['stop_price']}` | Target: `₹{auto_pick['target_price']}`\n"
                f"Qty: `{auto_pick['lots']} Lot ({auto_pick['quantity']})` | Risk: `₹{auto_pick['risk_inr']:.0f}`\n"
                f"NIFTY Spot: `{spot_ltp:.2f}` | Breadth: `{scanner_data['advances']}G / {scanner_data['declines']}R`"
            )
            ok_tg, _ = send_telegram_alert(tg_token, tg_chat, msg)
            if ok_tg:
                st.session_state["last_tg_key"] = sig_key

    preview_ce = auto_pick_strike_v84(chain_cur, spot_ltp, "CE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)
    preview_pe = auto_pick_strike_v84(chain_cur, spot_ltp, "PE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)
    live_summary = sync_open_paper_trades(chain_cur, client=client, tg_token=tg_token, tg_chat=tg_chat)

    st.session_state["market_data"] = {
        "updated_ist": now_ist().strftime("%H:%M:%S IST"),
        "fut_meta": fut_meta,
        "exp_cur": exp_cur,
        "exp_nxt": exp_nxt,
        "spot_5m": spot_5m,
        "fut_5m": fut_5m,
        "chain_cur": chain_cur,
        "chain_nxt": chain_nxt,
        "spot_ltp": spot_ltp,
        "vix": vix_val,
        "analytics_cur": analytics_cur,
        "analytics_nxt": analytics_nxt,
        "oi_vote": oi_vote,
        "scanner": scanner_data,
        "signal": signal,
        "auto_pick": auto_pick,
        "preview_ce": preview_ce,
        "preview_pe": preview_pe
    }
    st.session_state["live_pnl_summary"] = live_summary


# ------------------------------------------------------------------------------
# 7. STREAMLIT MOBILE-FIRST PERSONAL PRO UI (V8.4)
# ------------------------------------------------------------------------------
st.set_page_config(page_title="NIFTY V8.4 Personal Pro", page_icon="📈", layout="wide")
init_session_state()

st.title("📈 NIFTY V8.4 PERSONAL PRO")
st.caption("Auto-Trendlines • Demand/Supply Zones • NIFTY 50 + NSE/BSE Scanner • Telegram Alerts • Paper Only")

with st.sidebar:
    st.header("🔐 Upstox & Live Speed")
    token = st.text_input("Access Token (Memory only)", type="password")
    refresh_clicked = st.button("🔄 Fetch Live Market Data", use_container_width=True, type="primary")
    auto_refresh = st.toggle("⚡ Auto-Refresh Live Mode", value=False)
    refresh_sec = st.selectbox("Refresh Speed (Seconds)", [10, 15, 30, 60], index=1)

    st.divider()
        st.subheader("📲 Telegram Phone Alerts")
    saved_tg_token, saved_tg_chat = "", ""
    try:
        saved_tg_token = str(st.secrets.get("telegram_bot_token", "")).strip()
        saved_tg_chat = str(st.secrets.get("telegram_chat_id", "")).strip()
    except Exception:
        pass

    if saved_tg_token and saved_tg_chat:
        st.success("✅ Telegram Saved in Secrets")
        tg_token, tg_chat = saved_tg_token, saved_tg_chat
    else:
        tg_token = st.text_input("Telegram Bot Token", type="password")
        tg_chat = st.text_input("Telegram Chat ID")
    if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
        ok, status = send_telegram_alert(tg_token, tg_chat, "✅ *NIFTY V8.4 Personal Pro*: Telegram Alerts Connected!")
        if ok:
            st.success("Test alert sent to your iPhone!")
        else:
            st.error(f"Telegram error: {status}")

    st.divider()
    st.subheader("🛡️ Personal Risk & Filters")
    risk_budget = st.number_input("Max Risk Per Trade (₹)", min_value=200.0, max_value=10000.0, value=CFG.default_risk_per_trade_inr, step=50.0)
    max_spread_pct = st.number_input("Max Bid-Ask Spread (%)", min_value=0.1, max_value=5.0, value=CFG.max_spread_pct, step=0.1)
    strict_time_filter = st.checkbox("Block 9:15-9:25 & 3:15-3:30 IST", value=True)
    require_oi_vote = st.checkbox("Require 3+3 OI Buildup Vote", value=True)

    st.divider()
    with st.expander("☁️ Google Sheets Auto-Save (Optional)"):
        st.text_input("Google Sheet URL", key="gsheet_url_input")
        st.text_area("Service Account JSON", key="gsheet_creds_json", height=90)
        if st.button("Connect & Sync Sheet"):
            st.session_state["paper_ledger"] = load_initial_ledger()
            st.rerun()
        if st.session_state.get("gsheet_sync_status"):
            st.caption(st.session_state["gsheet_sync_status"])

    st.success("PAPER TRADING: ON\n\nREAL ORDERS: DISABLED")

custom_stocks_default = "HAL, BEL, IRCTC, ZOMATO, TATAPOWER"
if "custom_stocks_input" not in st.session_state:
    st.session_state["custom_stocks_input"] = custom_stocks_default

if refresh_clicked:
    if not token:
        st.error("Pehlan Sidebar vich Upstox Access Token paste karo.")
    else:
        with st.spinner("Trendlines, Demand/Supply, NIFTY 50 Scanner te Option Chain load ho reha hai..."):
            try:
                fetch_and_update_market_data(
                    token, risk_budget, max_spread_pct, strict_time_filter,
                    require_oi_vote, st.session_state["custom_stocks_input"], tg_token, tg_chat
                )
                st.toast("V8.4 Personal Pro Updated!", icon="✅")
            except Exception as e:
                st.error(f"Error: {e}")


def render_main_desk():
    if auto_refresh and token:
        try:
            fetch_and_update_market_data(
                token, risk_budget, max_spread_pct, strict_time_filter,
                require_oi_vote, st.session_state["custom_stocks_input"], tg_token, tg_chat
            )
        except Exception as e:
            st.warning(f"Auto-refresh error: {e}")

    tab1, tab2, tab3, tab4 = st.tabs(["🎯 My Pro Desk", "🔍 NSE/BSE Scanner", "⛓️ Option Chain", "📝 Paper Trades & CSV"])
    md = st.session_state["market_data"]
    live_trades = st.session_state["live_pnl_summary"]

    with tab1:
        if not md:
            st.info("Sidebar (`>>`) khol ke Upstox Access Token paste karo te **Fetch Live Market Data** te tap karo.")
        else:
            if live_trades:
                for lt in live_trades:
                    trail_tag = " | 🔄 SL Trailed!" if lt["trailed"] else ""
                    st.info(
                        f"**OPEN TRADE:** {lt['contract']} | Entry: ₹{lt['entry']} | "
                        f"Live Bid: ₹{lt['live_bid']} | SL: ₹{lt['stop']} | Target: ₹{lt['target']} | "
                        f"**Live P&L: ₹{lt['live_pnl']:+,.2f}**{trail_tag}"
                    )

            sig = md["signal"]
            an = md["analytics_cur"]
            oi_vote = md["oi_vote"]
            scan = md["scanner"]
            spot_last = md["spot_5m"].iloc[-1]
            fut_last = md["fut_5m"].iloc[-1] if not md["fut_5m"].empty else None

            pick = md["auto_pick"]
            if pick is not None:
                st.success(
                    f"🎯 **AUTO SIGNAL PICK:** Buy **{int(pick['strike'])} {pick['option_type']}** @ **₹{pick['entry_price']}** | "
                    f"SL: **₹{pick['stop_price']}** | Target: **₹{pick['target_price']}** | "
                    f"Qty: **{pick['lots']} Lot ({pick['quantity']})** | Risk: **₹{pick['risk_inr']:.0f}**"
                )
                if st.button("⚡ Execute Auto-Picked Paper Trade Now", type="primary", use_container_width=True):
                    try:
                        tid = open_paper_trade(
                            pick["expiry"], pick["option_type"], pick["strike"], pick["lot_size"],
                            pick["entry_price"], pick["stop_price"], pick["target_price"],
                            risk_budget, instrument_key=pick["instrument_key"], notes="AUTO_V84_SIGNAL"
                        )
                        st.toast(f"Paper Trade Opened: {tid}", icon="🚀")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
            else:
                st.warning(f"⏸️ **STATUS:** `{sig['decision']}` — **{sig['reason']}**")

            # Top KPIs
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("NIFTY Spot", f"{md['spot_ltp']:.2f}")
            c2.metric("NIFTY 50 Breadth", f"{scan['advances']}G / {scan['declines']}R", scan["breadth_bias"])
            c3.metric("ADX-14 & VIX", f"{spot_last['adx_14']:.1f} | {md['vix']}" if finite(spot_last.get("adx_14")) else "N/A")
            c4.metric("ATM PCR", an["atm_pcr"])

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("3+3 OI Vote", oi_vote["vote_bias"], f"CE:{oi_vote['bullish_ce']}/3 | PE:{oi_vote['bullish_pe']}/3")
            c6.metric("Max Pain", f"{an['max_pain']:.0f}" if an["max_pain"] else "N/A")
            c7.metric("Res / Sup", f"{int(an['resistance'])} / {int(an['support'])}" if an["resistance"] and an["support"] else "N/A")
            if fut_last is not None:
                c8.metric("Futures OI (5m)", f"{fut_last['futures_oi']:,.0f}", f"{fut_last['futures_oi_change']:+,.0f}")

            # Chart Overlay Controls
            ov1, ov2, ov3 = st.columns(3)
            show_zones = ov1.checkbox("Demand/Supply & Trendlines", value=True)
            show_st = ov2.checkbox("Supertrend (10,3)", value=True)
            show_bb = ov3.checkbox("Bollinger Bands", value=False)

            df_plot = md["spot_5m"].tail(60).copy()
            df_plot["time_ist"] = df_plot["timestamp"].dt.tz_convert(IST)
            zt = detect_zones_and_trendlines(df_plot)

            fig = go.Figure(data=[
                go.Candlestick(
                    x=df_plot["time_ist"], open=df_plot["open"], high=df_plot["high"],
                    low=df_plot["low"], close=df_plot["close"], name="NIFTY 5m"
                ),
                go.Scatter(x=df_plot["time_ist"], y=df_plot["ema_9"], name="EMA 9", line=dict(width=1.3)),
                go.Scatter(x=df_plot["time_ist"], y=df_plot["ema_21"], name="EMA 21", line=dict(width=1.3)),
                go.Scatter(x=df_plot["time_ist"], y=df_plot["vwap"], name="Daily VWAP", line=dict(width=2, dash="dot"))
            ])

            if show_st and "supertrend" in df_plot:
                fig.add_trace(go.Scatter(x=df_plot["time_ist"], y=df_plot["supertrend"], name="Supertrend", line=dict(width=1.8, color="#ab47bc")))
            if show_bb and "bb_upper" in df_plot:
                fig.add_trace(go.Scatter(x=df_plot["time_ist"], y=df_plot["bb_upper"], name="BB Upper", line=dict(width=1, dash="dash", color="gray")))
                fig.add_trace(go.Scatter(x=df_plot["time_ist"], y=df_plot["bb_lower"], name="BB Lower", line=dict(width=1, dash="dash", color="gray")))

            if show_zones and zt:
                if "supply" in zt:
                    fig.add_hrect(y0=zt["supply"][0], y1=zt["supply"][1], fillcolor="rgba(239,83,80,0.14)", line_width=0, annotation_text="Supply Zone")
                if "demand" in zt:
                    fig.add_hrect(y0=zt["demand"][0], y1=zt["demand"][1], fillcolor="rgba(38,166,154,0.14)", line_width=0, annotation_text="Demand Zone")
                if zt.get("res_line"):
                    rl = zt["res_line"]
                    fig.add_shape(type="line", x0=rl["x0"], y0=rl["y0"], x1=rl["x1"], y1=rl["y1"], line=dict(color="#ef5350", width=1.5, dash="dash"))
                if zt.get("sup_line"):
                    sl = zt["sup_line"]
                    fig.add_shape(type="line", x0=sl["x0"], y0=sl["y0"], x1=sl["x1"], y1=sl["y1"], line=dict(color="#26a69a", width=1.5, dash="dash"))

            fig.update_layout(xaxis_rangeslider_visible=False, height=400, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("📊 15-Indicator Technical Matrix & Zones", expanded=False):
                ind_summary = pd.DataFrame([
                    {"Indicator": "EMA 9 / EMA 21", "Value": f"{spot_last['ema_9']:.1f} / {spot_last['ema_21']:.1f}", "Bias": "BULLISH" if spot_last["ema_9"] > spot_last["ema_21"] else "BEARISH"},
                    {"Indicator": "EMA 50 Trend", "Value": f"{spot_last['ema_50']:.1f}", "Bias": "ABOVE" if spot_last["close"] > spot_last["ema_50"] else "BELOW"},
                    {"Indicator": "Daily IST VWAP", "Value": f"{spot_last['vwap']:.1f}", "Bias": "ABOVE" if spot_last["close"] > spot_last["vwap"] else "BELOW"},
                    {"Indicator": "Supertrend (10,3)", "Value": f"{spot_last['supertrend']:.1f}" if finite(spot_last.get("supertrend")) else "N/A", "Bias": "BULLISH" if spot_last.get("st_dir") == 1 else "BEARISH"},
                    {"Indicator": "RSI (14)", "Value": f"{spot_last['rsi_14']:.1f}" if finite(spot_last.get("rsi_14")) else "N/A", "Bias": "BULL_ZONE" if 50 <= spot_last.get("rsi_14", 0) <= 70 else ("BEAR_ZONE" if 30 <= spot_last.get("rsi_14", 0) < 50 else "EXTREME")},
                    {"Indicator": "MACD / Signal", "Value": f"{spot_last['macd']:.2f} / {spot_last['macd_signal']:.2f}", "Bias": "BULLISH" if spot_last["macd"] > spot_last["macd_signal"] else "BEARISH"},
                    {"Indicator": "ADX (14)", "Value": f"{spot_last['adx_14']:.1f}" if finite(spot_last.get("adx_14")) else "N/A", "Bias": "TRENDING" if spot_last.get("adx_14", 0) >= 20 else "SIDEWAYS"},
                    {"Indicator": "ATR (14) Volatility", "Value": f"{spot_last['atr_14']:.1f} pts" if finite(spot_last.get("atr_14")) else "N/A", "Bias": "ACTIVE"},
                    {"Indicator": "Stochastic %K (14)", "Value": f"{spot_last['stoch_k']:.1f}" if finite(spot_last.get("stoch_k")) else "N/A", "Bias": "OVERBOUGHT" if spot_last.get("stoch_k", 50) > 80 else ("OVERSOLD" if spot_last.get("stoch_k", 50) < 20 else "NEUTRAL")},
                    {"Indicator": "CCI (20)", "Value": f"{spot_last['cci_20']:.1f}" if finite(spot_last.get("cci_20")) else "N/A", "Bias": "BULLISH" if spot_last.get("cci_20", 0) > 100 else ("BEARISH" if spot_last.get("cci_20", 0) < -100 else "NEUTRAL")},
                    {"Indicator": "Bollinger Bands", "Value": f"{spot_last['bb_lower']:.0f} - {spot_last['bb_upper']:.0f}" if finite(spot_last.get("bb_upper")) else "N/A", "Bias": "RANGE"},
                    {"Indicator": "Supply / Demand Zone", "Value": f"Sup: {zt.get('supply')} | Dem: {zt.get('demand')}" if zt else "N/A", "Bias": "KEY_ZONES"}
                ])
                st.dataframe(ind_summary, use_container_width=True, hide_index=True)

            with st.expander(f"🗳️ 3 CE + 3 PE ATM OI Vote (ATM: {oi_vote['atm']}) & Auto Strike Preview", expanded=True):
                if not oi_vote["table"].empty:
                    st.dataframe(oi_vote["table"], use_container_width=True, hide_index=True)
                p_ce, p_pe = md.get("preview_ce"), md.get("preview_pe")
                if p_ce:
                    st.write(f"**Call Setup:** Buy `{int(p_ce['strike'])} CE` @ `₹{p_ce['entry_price']}` | SL `₹{p_ce['stop_price']}` | Target `₹{p_ce['target_price']}` | Qty `{p_ce['quantity']}` (Risk `₹{p_ce['risk_inr']:.0f}`)")
                if p_pe:
                    st.write(f"**Put Setup:** Buy `{int(p_pe['strike'])} PE` @ `₹{p_pe['entry_price']}` | SL `₹{p_pe['stop_price']}` | Target `₹{p_pe['target_price']}` | Qty `{p_pe['quantity']}` (Risk `₹{p_pe['risk_inr']:.0f}`)")

    with tab2:
        st.subheader("🔍 Live NSE / BSE Stock Scanner (NIFTY 50 + Custom Watchlist)")
        st.text_input("Custom NSE/BSE Symbols (Comma separated)", key="custom_stocks_input")
        if not md or md["scanner"]["df"].empty:
            st.info("Live stock scanner dekhan layi Sidebar ton Fetch Live Market Data te tap karo.")
        else:
            sc = md["scanner"]
            s1, s2, s3 = st.columns(3)
            s1.metric("NIFTY 50 Advances", sc["advances"])
            s2.metric("NIFTY 50 Declines", sc["declines"])
            s3.metric("Market Breadth", sc["breadth_bias"])

            filt = st.radio("Filter Stocks", ["ALL", "STRONG_BREAKOUT", "STRONG_BREAKDOWN"], horizontal=True)
            sdf = sc["df"]
            if filt != "ALL":
                sdf = sdf[sdf["Signal"] == filt]
            st.dataframe(sdf, use_container_width=True, hide_index=True)

    with tab3:
        if not md:
            st.info("Option Chain dekhan layi pehlan Live Data fetch karo.")
        else:
            exp_choice = st.radio(
                "Select Expiry",
                ["Current Expiry", "Next Expiry"] if not md["chain_nxt"].empty else ["Current Expiry"],
                horizontal=True
            )
            active_chain = md["chain_cur"] if exp_choice == "Current Expiry" else md["chain_nxt"]
            active_meta = md["exp_cur"] if exp_choice == "Current Expiry" else md["exp_nxt"]
            active_an = md["analytics_cur"] if exp_choice == "Current Expiry" else md["analytics_nxt"]

            st.subheader(f"Expiry: {active_meta['expiry']} | Lot: {active_meta['lot_size']} | PCR: {active_an['atm_pcr']} | Max Pain: {active_an['max_pain']}")
            spot = md["spot_ltp"]
            near = active_chain[(active_chain["strike"] >= spot - 400) & (active_chain["strike"] <= spot + 400)]

            chart_mode = st.radio("OI Chart View", ["Total OI", "Today's OI Change"], horizontal=True)
            col_name = "oi" if chart_mode == "Total OI" else "oi_change"
            ce_chart = near[near["option_type"] == "CE"].sort_values("strike")
            pe_chart = near[near["option_type"] == "PE"].sort_values("strike")

            oi_fig = go.Figure()
            oi_fig.add_trace(go.Bar(x=ce_chart["strike"], y=ce_chart[col_name], name="CE (Resistance)", marker_color="#ef5350"))
            oi_fig.add_trace(go.Bar(x=pe_chart["strike"], y=pe_chart[col_name], name="PE (Support)", marker_color="#26a69a"))
            oi_fig.add_vline(x=spot, line_dash="dash", line_color="orange", annotation_text="Spot")
            oi_fig.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(oi_fig, use_container_width=True)

            ce = near[near["option_type"] == "CE"][["strike", "ltp", "oi", "oi_change"]].rename(columns={"ltp": "CE_LTP", "oi": "CE_OI", "oi_change": "CE_OI_Chg"})
            pe = near[near["option_type"] == "PE"][["strike", "ltp", "oi", "oi_change"]].rename(columns={"ltp": "PE_LTP", "oi": "PE_OI", "oi_change": "PE_OI_Chg"})
            merged_oc = pd.merge(ce, pe, on="strike", how="outer").sort_values("strike")
            st.dataframe(merged_oc, use_container_width=True, hide_index=True)

    with tab4:
        if live_trades:
            st.subheader("🟢 Live Open Position")
            st.dataframe(pd.DataFrame(live_trades), use_container_width=True, hide_index=True)
            st.divider()

        st.subheader("Paper Trade Ledger & CSV Backup")
        ledger = st.session_state["paper_ledger"]
        if not ledger.empty:
            open_trades = ledger[ledger["status"] == "OPEN"]
            if not open_trades.empty:
                c1, c2, c3 = st.columns([2, 1, 1])
                tid_to_close = c1.selectbox("Close Trade ID", open_trades["trade_id"].tolist())
                exit_p = c2.number_input("Exit Price", value=105.0, step=0.5)
                if c3.button("✅ Close Trade"):
                    cli = UpstoxReadOnlyClient(token) if token else None
                    close_paper_trade(tid_to_close, exit_p, client=cli, tg_token=tg_token, tg_chat=tg_chat)
                    st.rerun()
            st.dataframe(ledger, use_container_width=True, hide_index=True)
        else:
            st.info("Haje koi paper trade nahi hai.")

        st.divider()
        uploaded = st.file_uploader("Upload Paper Trades CSV", type=["csv"], key="ledger_csv")
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                for col in PAPER_COLUMNS:
                    if col not in df_up.columns:
                        df_up[col] = np.nan
                save_ledger_everywhere(df_up[PAPER_COLUMNS].copy())
                st.success(f"Loaded {len(df_up)} trades!")
            except Exception as e:
                st.error(f"CSV error: {e}")

        csv_bytes = st.session_state["paper_ledger"].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Paper Ledger CSV",
            data=csv_bytes,
            file_name=f"v84_paper_trades_{now_ist().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )


if auto_refresh and hasattr(st, "fragment"):
    @st.fragment(run_every=int(refresh_sec))
    def live_desk_fragment():
        render_main_desk()
    live_desk_fragment()
else:
    render_main_desk()
