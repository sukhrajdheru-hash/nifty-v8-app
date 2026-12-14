# ==============================================================================
# NIFTY INTRADAY TRADING SOFTWARE — V8.3 PRO (iPhone / Mobile Streamlit Edition)
# Dual-Expiry | Bid-Ask Spread Guard | ADX/VIX/Time Filter | 3+3 OI Vote
# Auto Strike & SL/Target | Exact Brokerage API | Google Sheets | Backtest Tab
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
class V83Config:
    underlying_key: str = "NSE_INDEX|Nifty 50"
    vix_key: str = "NSE_INDEX|India VIX"
    candle_unit: str = "minutes"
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


CFG = V83Config()

PAPER_COLUMNS = [
    "trade_id", "entry_time_ist", "exit_time_ist", "expiry", "instrument_key",
    "option_type", "strike", "lot_size", "quantity", "entry_price",
    "stop_price", "target_price", "exit_price", "status", "gross_pnl",
    "estimated_charges", "slippage_cost", "net_pnl", "exit_reason", "notes"
]


# ------------------------------------------------------------------------------
# 2. CORE HELPERS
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
    """Enforces Bid-Ask spread limit during live hours; allows LTP fallback when market is closed."""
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
# 3. READ-ONLY UPSTOX CLIENT & BROKERAGE API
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
            "instrument_token": instrument_key,
            "quantity": int(quantity),
            "product": "I",
            "transaction_type": "BUY",
            "price": float(entry_price)
        }).get("data", {})
        s_pay = client.get("/v2/charges/brokerage", {
            "instrument_token": instrument_key,
            "quantity": int(quantity),
            "product": "I",
            "transaction_type": "SELL",
            "price": float(exit_price)
        }).get("data", {})
        b_tot = float((b_pay.get("charges") or b_pay).get("total", 0) or 0)
        s_tot = float((s_pay.get("charges") or s_pay).get("total", 0) or 0)
        total = round(b_tot + s_tot, 2)
        if total > 0:
            return total, "UPSTOX_EXACT_API"
    except Exception:
        pass
    return 45.0, "ESTIMATED_FALLBACK"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_nearest_nifty_future() -> dict:
    url = "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    df = pd.read_json(BytesIO(resp.content), compression="gzip")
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
    x = x[(x["expiry_date"] >= today) & (x["lot_size"] > 0)].sort_values("expiry_date")
    if x.empty:
        raise ValueError("Koi active NIFTY Futures contract nahi milya.")
    row = x.iloc[0]
    return {
        "instrument_key": str(row["instrument_key"]).strip(),
        "trading_symbol": str(row["trading_symbol"]),
        "expiry": str(row["expiry_date"]),
        "lot_size": int(row["lot_size"])
    }


def parse_upstox_candles(payload: dict, instrument_key: str) -> pd.DataFrame:
    rows = (payload.get("data") or {}).get("candles", [])
    records = []
    for r in rows:
        if len(r) < 6:
            continue
        records.append({
            "timestamp": r[0], "open": r[1], "high": r[2], "low": r[3],
            "close": r[4], "volume": r[5], "oi": r[6] if len(r) > 6 else np.nan,
            "instrument_key": instrument_key
        })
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
# 4. V8.3 INDICATORS (EMA, RSI, MACD, DAILY VWAP, ATR-14, ADX-14)
# ------------------------------------------------------------------------------
def add_indicators_v83(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["ema_9"] = x["close"].ewm(span=9, adjust=False).mean()
    x["ema_21"] = x["close"].ewm(span=21, adjust=False).mean()

    delta = x["close"].diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    fast = x["close"].ewm(span=12, adjust=False).mean()
    slow = x["close"].ewm(span=26, adjust=False).mean()
    x["macd"] = fast - slow
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()

    # Daily-Reset IST VWAP
    ist_dates = x["timestamp"].dt.tz_convert(IST).dt.date
    typical = (x["high"] + x["low"] + x["close"]) / 3.0
    cum_tp_vol = (typical * x["volume"]).groupby(ist_dates).cumsum()
    cum_vol = x["volume"].groupby(ist_dates).cumsum().replace(0, np.nan)
    x["vwap"] = cum_tp_vol / cum_vol

    # ATR-14 & ADX-14
    prev_close = x["close"].shift(1)
    tr = pd.concat([
        x["high"] - x["low"],
        (x["high"] - prev_close).abs(),
        (x["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    atr_14 = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["atr_14"] = atr_14

    up_move = x["high"].diff()
    down_move = -x["low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=x.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=x.index)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_14.replace(0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_14.replace(0, np.nan))
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    x["adx_14"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    x["avg_volume_3_prev"] = x["volume"].shift(1).rolling(3, min_periods=3).mean()
    x["volume_ratio"] = x["volume"] / x["avg_volume_3_prev"].replace(0, np.nan)
    return x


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
        "atm": atm,
        "source": "SESSION_SNAPSHOT" if use_prev_snap else "DAY_VS_PREV_CLOSE",
        "bullish_ce": bullish_ce,
        "bullish_pe": bullish_pe,
        "bearish_ce": bearish_ce,
        "bearish_pe": bearish_pe,
        "vote_bias": vote_bias,
        "table": display_df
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


def auto_pick_strike_v83(
    chain: pd.DataFrame,
    spot: float,
    side: str,
    expiry: str,
    lot_size: int,
    risk_budget: float,
    max_spread_pct: float
) -> Optional[dict]:
    """Selects liquid strike near ATM passing Bid-Ask Spread Guard and calculates Entry, SL, Target & Lots."""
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
                "expiry": expiry,
                "option_type": side,
                "strike": float(row["strike"]),
                "instrument_key": str(row.get("instrument_key") or f"NIFTY_{expiry}_{int(row['strike'])}_{side}"),
                "lot_size": int(lot_size),
                "lots": int(lots),
                "quantity": int(lots * lot_size),
                "entry_price": round(ask, 2),
                "stop_price": stop_price,
                "target_price": target_price,
                "spread_pct": sp_pct,
                "spread_note": sp_note,
                "risk_inr": round(sl_points * lots * lot_size, 2),
                "reward_inr": round((target_price - ask) * lots * lot_size, 2)
            }
    return None


def evaluate_signal_v83(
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
        and last["macd"] > last["macd_signal"]
        and 50 <= last["rsi_14"] <= 70
        and pcr >= 1.05
        and fut_oi_chg > 0
        and bull_oi_ok
    )
    bearish = (
        last["ema_9"] < last["ema_21"]
        and last["close"] < last["vwap"]
        and last["macd"] < last["macd_signal"]
        and 30 <= last["rsi_14"] <= 50
        and pcr <= 0.95
        and fut_oi_chg > 0
        and bear_oi_ok
    )

    if bullish:
        return {"decision": "WATCH_CALL", "bias": "BULLISH", "reason": "ALL_V83_PRO_GATES_PASS"}
    if bearish:
        return {"decision": "WATCH_PUT", "bias": "BEARISH", "reason": "ALL_V83_PRO_GATES_PASS"}
    return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": f"NO_CONFLUENCE (OI Vote: {vote_bias})"}


# ------------------------------------------------------------------------------
# 6. GOOGLE SHEETS AUTO-SYNC + PAPER LEDGER + TRAILING STOP-LOSS + BACKTEST
# ------------------------------------------------------------------------------
def get_gsheet_worksheet():
    creds_dict = None
    sheet_url = None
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
    reason: str = "MANUAL_EXIT"
):
    ledger = st.session_state["paper_ledger"]
    mask = (ledger["trade_id"] == trade_id) & (ledger["status"] == "OPEN")
    if not mask.any():
        raise ValueError("Open trade nahi milya.")
    idx = ledger.index[mask][0]
    entry = float(ledger.at[idx, "entry_price"])
    qty = int(ledger.at[idx, "quantity"])
    ikey = str(ledger.at[idx, "instrument_key"])

    charges, charge_src = fetch_exact_round_trip_charges(client, ikey, qty, entry, float(exit_price))
    gross = (float(exit_price) - entry) * qty
    ledger.at[idx, "exit_price"] = float(exit_price)
    ledger.at[idx, "exit_time_ist"] = now_ist().isoformat()
    ledger.at[idx, "gross_pnl"] = round(gross, 2)
    ledger.at[idx, "estimated_charges"] = charges
    ledger.at[idx, "slippage_cost"] = 0.0
    ledger.at[idx, "net_pnl"] = round(gross - charges, 2)
    ledger.at[idx, "status"] = "CLOSED"
    ledger.at[idx, "exit_reason"] = reason
    old_note = "" if pd.isna(ledger.at[idx, "notes"]) else str(ledger.at[idx, "notes"])
    ledger.at[idx, "notes"] = f"{old_note} | {charge_src}".strip(" |")
    save_ledger_everywhere(ledger)


def sync_open_paper_trades(chain: pd.DataFrame, client: Optional[UpstoxReadOnlyClient] = None) -> list[dict]:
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

        if bid <= stop:
            close_paper_trade(str(trade["trade_id"]), bid, client=client, reason="AUTO_PAPER_SL")
            st.toast(f"SL Hit: {trade['trade_id']} closed @ ₹{bid:.2f}", icon="🛑")
        elif bid >= target:
            close_paper_trade(str(trade["trade_id"]), bid, client=client, reason="AUTO_PAPER_TARGET")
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


def run_candle_backtest(df_raw: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """No-look-ahead (1-bar shifted) EMA + Daily VWAP + ADX-14 backtest on uploaded CSV."""
    x = df_raw.copy()
    x.columns = [str(c).strip().lower() for c in x.columns]
    ts_col = next((c for c in ["timestamp", "datetime", "time", "snapshot_ts_utc"] if c in x.columns), None)
    if not ts_col or not {"open", "high", "low", "close"}.issubset(x.columns):
        raise ValueError("CSV vich timestamp, open, high, low, close columns hone zaroori han.")
    if "volume" not in x.columns:
        x["volume"] = 1000.0
    x["timestamp"] = pd.to_datetime(x[ts_col], errors="coerce", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=["timestamp", "open", "high", "low", "close"]).sort_values("timestamp").reset_index(drop=True)
    if len(x) < 60:
        raise ValueError("Backtest layi ghato-ghat 60 candle rows chahidiyan han.")

    ind = add_indicators_v83(x)
    bull = (ind["ema_9"] > ind["ema_21"]) & (ind["close"] > ind["vwap"]) & (ind["adx_14"] >= 20) & (ind["rsi_14"].between(50, 70))
    bear = (ind["ema_9"] < ind["ema_21"]) & (ind["close"] < ind["vwap"]) & (ind["adx_14"] >= 20) & (ind["rsi_14"].between(30, 50))
    ind["raw_sig"] = np.where(bull, 1, np.where(bear, -1, 0))
    # 1-bar lag to prevent look-ahead bias
    ind["pos"] = ind["raw_sig"].shift(1).fillna(0)
    ind["bar_ret"] = ind["close"].pct_change().fillna(0)
    ind["turnover"] = ind["pos"].diff().abs().fillna(ind["pos"].abs())
    ind["net_ret"] = (ind["pos"] * ind["bar_ret"]) - (ind["turnover"] * 0.0004)
    ind["equity"] = (1.0 + ind["net_ret"]).cumprod()
    ind["drawdown"] = (ind["equity"] / ind["equity"].cummax()) - 1.0

    active = ind.loc[ind["pos"] != 0, "net_ret"]
    stats = {
        "total_bars": int(len(ind)),
        "active_bars": int(len(active)),
        "total_return_pct": round(float((ind["equity"].iloc[-1] - 1.0) * 100.0), 2),
        "win_rate_pct": round(float((active > 0).mean() * 100.0), 2) if len(active) else 0.0,
        "max_drawdown_pct": round(float(ind["drawdown"].min() * 100.0), 2)
    }
    return stats, ind


def fetch_and_update_market_data(
    token: str,
    risk_budget: float,
    max_spread_pct: float,
    strict_time_filter: bool,
    require_oi_vote: bool
):
    client = UpstoxReadOnlyClient(token)
    profile = client.get("/v2/user/profile").get("data", {})
    fut_meta = fetch_nearest_nifty_future()
    exp_both = fetch_dual_option_expiries(client)
    exp_cur = exp_both["current"]
    exp_nxt = exp_both["next"]
    vix_val = fetch_india_vix(client)

    spot_raw = fetch_intraday_candles(client, CFG.underlying_key, CFG.candle_interval)
    spot_5m = add_indicators_v83(filter_completed_candles(spot_raw, CFG.candle_interval))

    fut_raw = fetch_intraday_candles(client, fut_meta["instrument_key"], CFG.futures_interval)
    fut_1m = filter_completed_candles(fut_raw, CFG.futures_interval)
    fut_5m = resample_futures_oi(fut_1m, target_minutes=CFG.candle_interval)

    chain_cur = fetch_option_chain(client, exp_cur["expiry"])
    spot_ltp = float(spot_5m.iloc[-1]["close"])
    analytics_cur = option_chain_analytics(chain_cur, spot_ltp)

    # Next expiry option chain & PCR (for rollover context)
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

    signal = evaluate_signal_v83(
        spot_5m, fut_5m, analytics_cur, oi_vote, vix_val,
        strict_time_filter=strict_time_filter,
        require_oi_vote=require_oi_vote
    )

    auto_pick = None
    if signal["decision"] == "WATCH_CALL":
        auto_pick = auto_pick_strike_v83(chain_cur, spot_ltp, "CE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)
    elif signal["decision"] == "WATCH_PUT":
        auto_pick = auto_pick_strike_v83(chain_cur, spot_ltp, "PE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)

    preview_ce = auto_pick_strike_v83(chain_cur, spot_ltp, "CE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)
    preview_pe = auto_pick_strike_v83(chain_cur, spot_ltp, "PE", exp_cur["expiry"], exp_cur["lot_size"], risk_budget, max_spread_pct)

    live_summary = sync_open_paper_trades(chain_cur, client=client)

    st.session_state["market_data"] = {
        "updated_ist": now_ist().strftime("%H:%M:%S IST"),
        "broker": profile.get("broker", "UPSTOX"),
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
        "signal": signal,
        "auto_pick": auto_pick,
        "preview_ce": preview_ce,
        "preview_pe": preview_pe
    }
    st.session_state["live_pnl_summary"] = live_summary


# ------------------------------------------------------------------------------
# 7. STREAMLIT MOBILE-FIRST PRO UI (V8.3 PRO)
# ------------------------------------------------------------------------------
st.set_page_config(page_title="NIFTY V8.3 PRO", page_icon="📈", layout="wide")
init_session_state()

st.title("📈 NIFTY V8.3 PRO — Intraday Desk")
st.caption("Dual-Expiry • Bid-Ask Spread Guard • ADX/VIX/Time Filter • 3+3 OI Vote • Exact Brokerage • Paper Only")

with st.sidebar:
    st.header("🔐 Upstox & Controls")
    token = st.text_input("Access Token (Memory only)", type="password")
    refresh_clicked = st.button("🔄 Fetch Live Market Data", use_container_width=True, type="primary")
    auto_refresh = st.toggle("⏱️ Auto-Refresh Live Mode", value=False)
    refresh_sec = st.selectbox("Refresh Interval (Seconds)", [15, 30, 60], index=1)

    st.divider()
    st.subheader("🛡️ Strategy & Risk Settings")
    risk_budget = st.number_input("Max Risk Per Trade (₹)", min_value=200.0, max_value=10000.0, value=CFG.default_risk_per_trade_inr, step=50.0)
    max_spread_pct = st.number_input("Max Bid-Ask Spread (%)", min_value=0.1, max_value=5.0, value=CFG.max_spread_pct, step=0.1)
    strict_time_filter = st.checkbox("Block 9:15-9:25 & 3:15-3:30 IST", value=True)
    require_oi_vote = st.checkbox("Require 3+3 OI Buildup Vote", value=True)

    st.divider()
    with st.expander("☁️ Google Sheets Auto-Save (Optional)"):
        st.text_input("Google Sheet URL", key="gsheet_url_input")
        st.text_area("Service Account JSON", key="gsheet_creds_json", height=100)
        if st.button("Connect & Sync Sheet"):
            st.session_state["paper_ledger"] = load_initial_ledger()
            st.rerun()
        if st.session_state.get("gsheet_sync_status"):
            st.caption(st.session_state["gsheet_sync_status"])

    st.success("PAPER TRADING: ON\n\nREAL ORDERS: DISABLED")

if refresh_clicked:
    if not token:
        st.error("Pehlan Sidebar vich Upstox Access Token paste karo.")
    else:
        with st.spinner("V8.3 Pro Dual-Expiry, ADX, VIX te Option Chain fetch ho reha hai..."):
            try:
                fetch_and_update_market_data(token, risk_budget, max_spread_pct, strict_time_filter, require_oi_vote)
                st.toast("V8.3 Pro Data Updated!", icon="✅")
            except Exception as e:
                st.error(f"Error: {e}")


def render_main_desk():
    if auto_refresh and token:
        try:
            fetch_and_update_market_data(token, risk_budget, max_spread_pct, strict_time_filter, require_oi_vote)
        except Exception as e:
            st.warning(f"Auto-refresh error: {e}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎯 Pro Desk", "⛓️ Dual Option Chain", "📝 Paper Trades", "📊 Backtest", "💾 Backup CSV"])
    md = st.session_state["market_data"]
    live_trades = st.session_state["live_pnl_summary"]

    with tab1:
        if not md:
            st.info("Sidebar khol ke Upstox Access Token paste karo te **Fetch Live Market Data** te tap karo.")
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
            an_nxt = md.get("analytics_nxt")
            oi_vote = md["oi_vote"]
            spot_last = md["spot_5m"].iloc[-1]
            fut_last = md["fut_5m"].iloc[-1] if not md["fut_5m"].empty else None

            pick = md["auto_pick"]
            if pick is not None:
                st.success(
                    f"🎯 **AUTO SIGNAL PICK:** Buy **{int(pick['strike'])} {pick['option_type']}** @ **₹{pick['entry_price']}** | "
                    f"SL: **₹{pick['stop_price']}** | Target: **₹{pick['target_price']}** | "
                    f"Qty: **{pick['lots']} Lot ({pick['quantity']})** | Risk: **₹{pick['risk_inr']:.0f}** ({pick['spread_note']})"
                )
                if st.button("⚡ Execute Auto-Picked Paper Trade Now", type="primary", use_container_width=True):
                    try:
                        tid = open_paper_trade(
                            pick["expiry"], pick["option_type"], pick["strike"], pick["lot_size"],
                            pick["entry_price"], pick["stop_price"], pick["target_price"],
                            risk_budget, instrument_key=pick["instrument_key"], notes="AUTO_V83_SIGNAL"
                        )
                        st.toast(f"Paper Trade Opened: {tid}", icon="🚀")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
            else:
                st.warning(f"⏸️ **STATUS:** `{sig['decision']}` — **{sig['reason']}**")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("NIFTY Spot", f"{md['spot_ltp']:.2f}")
            c2.metric("ADX-14 (Trend)", f"{spot_last['adx_14']:.1f}" if finite(spot_last.get("adx_14")) else "N/A",
                      "Trending" if finite(spot_last.get("adx_14")) and spot_last["adx_14"] >= CFG.adx_min_trend else "Choppy <20")
            c3.metric("India VIX", f"{md['vix']}" if md["vix"] is not None else "N/A")
            nxt_pcr_txt = f"Next PCR: {an_nxt['atm_pcr']}" if an_nxt and an_nxt.get("atm_pcr") else None
            c4.metric("Current PCR", an["atm_pcr"], nxt_pcr_txt)

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("3+3 OI Vote", oi_vote["vote_bias"], f"CE:{oi_vote['bullish_ce']}/3 | PE:{oi_vote['bullish_pe']}/3")
            c6.metric("Max Pain", f"{an['max_pain']:.0f}" if an["max_pain"] else "N/A")
            c7.metric("Res / Sup", f"{int(an['resistance'])} / {int(an['support'])}" if an["resistance"] and an["support"] else "N/A")
            if fut_last is not None:
                c8.metric("Futures OI (5m)", f"{fut_last['futures_oi']:,.0f}", f"{fut_last['futures_oi_change']:+,.0f}")

            df_plot = md["spot_5m"].tail(60).copy()
            df_plot["time_ist"] = df_plot["timestamp"].dt.tz_convert(IST)
            fig = go.Figure(data=[
                go.Candlestick(
                    x=df_plot["time_ist"], open=df_plot["open"], high=df_plot["high"],
                    low=df_plot["low"], close=df_plot["close"], name="NIFTY 5m"
                ),
                go.Scatter(x=df_plot["time_ist"], y=df_plot["ema_9"], name="EMA 9", line=dict(width=1.5)),
                go.Scatter(x=df_plot["time_ist"], y=df_plot["ema_21"], name="EMA 21", line=dict(width=1.5)),
                go.Scatter(x=df_plot["time_ist"], y=df_plot["vwap"], name="Daily VWAP", line=dict(width=2, dash="dot"))
            ])
            fig.update_layout(xaxis_rangeslider_visible=False, height=380, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig, use_container_width=True)

            with st.expander(f"🗳️ 3 CE + 3 PE ATM OI Vote Details (ATM: {oi_vote['atm']})", expanded=True):
                if not oi_vote["table"].empty:
                    st.dataframe(oi_vote["table"], use_container_width=True, hide_index=True)

            with st.expander("📐 Auto Strike & Spread-Checked Preview (CE & PE)"):
                p_ce, p_pe = md.get("preview_ce"), md.get("preview_pe")
                if p_ce:
                    st.write(f"**Call Setup:** Buy `{int(p_ce['strike'])} CE` @ `₹{p_ce['entry_price']}` | SL `₹{p_ce['stop_price']}` | Target `₹{p_ce['target_price']}` | Qty `{p_ce['quantity']}` | Risk `₹{p_ce['risk_inr']:.0f}` ({p_ce['spread_note']})")
                else:
                    st.write("**Call Setup:** Blocked by Bid-Ask Spread Guard or Risk Budget.")
                if p_pe:
                    st.write(f"**Put Setup:** Buy `{int(p_pe['strike'])} PE` @ `₹{p_pe['entry_price']}` | SL `₹{p_pe['stop_price']}` | Target `₹{p_pe['target_price']}` | Qty `{p_pe['quantity']}` | Risk `₹{p_pe['risk_inr']:.0f}` ({p_pe['spread_note']})")
                else:
                    st.write("**Put Setup:** Blocked by Bid-Ask Spread Guard or Risk Budget.")

    with tab2:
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

            st.subheader(f"Expiry: {active_meta['expiry']} | Lot Size: {active_meta['lot_size']} | PCR: {active_an['atm_pcr']} | Max Pain: {active_an['max_pain']}")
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

            ce = near[near["option_type"] == "CE"][["strike", "ltp", "oi", "oi_change"]].rename(
                columns={"ltp": "CE_LTP", "oi": "CE_OI", "oi_change": "CE_OI_Chg"}
            )
            pe = near[near["option_type"] == "PE"][["strike", "ltp", "oi", "oi_change"]].rename(
                columns={"ltp": "PE_LTP", "oi": "PE_OI", "oi_change": "PE_OI_Chg"}
            )
            merged_oc = pd.merge(ce, pe, on="strike", how="outer").sort_values("strike")
            st.dataframe(merged_oc, use_container_width=True, hide_index=True)

    with tab3:
        if live_trades:
            st.subheader("🟢 Live Open Position")
            st.dataframe(pd.DataFrame(live_trades), use_container_width=True, hide_index=True)
            st.divider()

        st.subheader("Manual Paper Trade Entry (Risk-Gated)")
        default_exp = md["exp_cur"]["expiry"] if md else now_ist().date().isoformat()
        default_lot = md["exp_cur"]["lot_size"] if md else 65
        with st.form("paper_entry_form"):
            col_a, col_b, col_c = st.columns(3)
            opt_type = col_a.selectbox("Option Type", ["CE", "PE"])
            strike = col_b.number_input("Strike", value=25000.0, step=50.0)
            lot_size = col_c.number_input("Lot Size", value=int(default_lot), step=1)
            col_d, col_e, col_f = st.columns(3)
            entry_p = col_d.number_input("Entry Price", value=100.0, step=0.5)
            stop_p = col_e.number_input("Stop Loss", value=92.0, step=0.5)
            target_p = col_f.number_input("Target", value=116.0, step=0.5)
            notes = st.text_input("Notes", value="Manual V8.3 Paper Trade")
            submitted = st.form_submit_button("➕ Open Paper Trade")
            if submitted:
                try:
                    ikey = ""
                    if md and not md["chain_cur"].empty:
                        m = md["chain_cur"][(md["chain_cur"]["strike"] == float(strike)) & (md["chain_cur"]["option_type"] == opt_type)]
                        if not m.empty:
                            ikey = str(m.iloc[0]["instrument_key"])
                    tid = open_paper_trade(default_exp, opt_type, strike, int(lot_size), entry_p, stop_p, target_p, risk_budget, instrument_key=ikey, notes=notes)
                    st.success(f"Paper Trade Opened: {tid}")
                except Exception as e:
                    st.error(str(e))

        st.divider()
        st.subheader("Paper Trade Ledger")
        ledger = st.session_state["paper_ledger"]
        if ledger.empty:
            st.info("Haje koi paper trade nahi hai.")
        else:
            open_trades = ledger[ledger["status"] == "OPEN"]
            if not open_trades.empty:
                st.markdown("**Close Open Trade Manually (Exact Upstox Charges)**")
                c1, c2, c3 = st.columns([2, 1, 1])
                tid_to_close = c1.selectbox("Select Trade ID", open_trades["trade_id"].tolist())
                exit_p = c2.number_input("Exit Price", value=105.0, step=0.5)
                if c3.button("✅ Close Trade"):
                    cli = UpstoxReadOnlyClient(token) if token else None
                    close_paper_trade(tid_to_close, exit_p, client=cli)
                    st.rerun()
            st.dataframe(ledger, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("📊 Historical Candle Strategy Backtest (No-Look-Ahead)")
        st.caption("Apni Google Drive wali purani NIFTY candle CSV (timestamp, open, high, low, close, volume) upload karke V8.3 strategy da Win-Rate te Drawdown check karo.")
        bt_file = st.file_uploader("Upload Candle CSV for Backtest", type=["csv"], key="bt_csv")
        if bt_file is not None:
            try:
                bt_df = pd.read_csv(bt_file, low_memory=False)
                stats, bt_out = run_candle_backtest(bt_df)
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Total Bars", stats["total_bars"])
                b2.metric("Return (%)", f"{stats['total_return_pct']:+.2f}%")
                b3.metric("Win Rate (%)", f"{stats['win_rate_pct']:.1f}%")
                b4.metric("Max Drawdown", f"{stats['max_drawdown_pct']:.2f}%")
                eq_fig = go.Figure(go.Scatter(x=bt_out["timestamp"], y=bt_out["equity"], name="Equity Curve"))
                eq_fig.update_layout(title="No-Look-Ahead Strategy Equity Curve", height=320, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(eq_fig, use_container_width=True)
            except Exception as e:
                st.error(f"Backtest Error: {e}")

    with tab5:
        st.subheader("CSV Backup & Restore")
        uploaded = st.file_uploader("Upload Paper Trades CSV", type=["csv"], key="ledger_csv")
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                for col in PAPER_COLUMNS:
                    if col not in df_up.columns:
                        df_up[col] = np.nan
                save_ledger_everywhere(df_up[PAPER_COLUMNS].copy())
                st.success(f"Loaded {len(df_up)} trades successfully!")
            except Exception as e:
                st.error(f"CSV read error: {e}")

        csv_bytes = st.session_state["paper_ledger"].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Paper Ledger CSV",
            data=csv_bytes,
            file_name=f"v83_paper_trades_{now_ist().strftime('%Y%m%d')}.csv",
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
