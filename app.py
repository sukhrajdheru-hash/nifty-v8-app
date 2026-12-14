# ==============================================================================
# NIFTY INTRADAY TRADING SOFTWARE — V8.1 (iPhone / Mobile Streamlit Edition)
# Auto-Refresh | Live Paper P&L + Trailing SL | Visual OI Chart | Daily VWAP
# ==============================================================================
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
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
class V8Config:
    underlying_key: str = "NSE_INDEX|Nifty 50"
    candle_unit: str = "minutes"
    candle_interval: int = 5
    futures_interval: int = 1
    warmup_bars: int = 50
    max_trades_per_day: int = 3
    max_daily_loss_inr: float = 1500.0
    max_risk_per_trade_inr: float = 500.0
    max_open_positions: int = 1
    trail_trigger_pct: float = 15.0
    trail_step_pct: float = 10.0


CFG = V8Config()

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


# ------------------------------------------------------------------------------
# 3. READ-ONLY UPSTOX CLIENT
# ------------------------------------------------------------------------------
class UpstoxReadOnlyClient:
    BASE = "https://api.upstox.com"

    def __init__(self, access_token: str, timeout=(5, 20)):
        if not access_token or not access_token.strip():
            raise ValueError("Access token khaali hai.")
        self._token = access_token.strip()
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


def filter_completed_candles(df: pd.DataFrame, interval_minutes: int) -> pd.DataFrame:
    asof = pd.Timestamp(now_ist()).tz_convert("UTC")
    end_ts = df["timestamp"] + pd.Timedelta(minutes=int(interval_minutes))
    return df.loc[end_ts <= asof].reset_index(drop=True)


# ------------------------------------------------------------------------------
# 4. V8.1 INDICATORS, RESAMPLER & OPTION CHAIN ANALYTICS
# ------------------------------------------------------------------------------
def add_indicators_v8(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["ema_9"] = x["close"].ewm(span=9, adjust=False).mean()
    x["ema_21"] = x["close"].ewm(span=21, adjust=False).mean()

    delta = x["close"].diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi_14"] = 100 - (100 / (1 + rs))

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

    # ATR-14
    prev_close = x["close"].shift(1)
    tr = pd.concat([
        x["high"] - x["low"],
        (x["high"] - prev_close).abs(),
        (x["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    x["atr_14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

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


def fetch_nearest_option_expiry(client: UpstoxReadOnlyClient) -> dict:
    payload = client.get("/v2/option/contract", {"instrument_key": CFG.underlying_key})
    df = pd.DataFrame(payload.get("data", []))
    df["expiry_date"] = pd.to_datetime(df["expiry"], errors="coerce").dt.date
    today = now_ist().date()
    df = df[(df["expiry_date"] >= today) & (pd.to_numeric(df["lot_size"], errors="coerce") > 0)]
    df = df.sort_values("expiry_date")
    row = df.iloc[0]
    return {"expiry": str(row["expiry_date"]), "lot_size": int(row["lot_size"])}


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
                "oi": md.get("oi"),
                "prev_oi": md.get("prev_oi"),
                "volume": md.get("volume"),
                "bid_price": md.get("bid_price"),
                "ask_price": md.get("ask_price"),
                "instrument_key": opt.get("instrument_key")
            })
    df = pd.DataFrame(rows)
    for c in ["strike", "ltp", "oi", "prev_oi", "volume", "bid_price", "ask_price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["oi_change"] = df["oi"] - df["prev_oi"]
    return df.dropna(subset=["strike", "oi"]).reset_index(drop=True)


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


def evaluate_signal_v8(ind_df: pd.DataFrame, fut_5m: pd.DataFrame, analytics: dict) -> dict:
    if len(ind_df) < CFG.warmup_bars:
        return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": f"WARMUP ({len(ind_df)}/{CFG.warmup_bars})"}

    last = ind_df.iloc[-1]
    pcr = analytics.get("atm_pcr")
    fut_oi_chg = float(fut_5m.iloc[-1]["futures_oi_change"]) if not fut_5m.empty and finite(fut_5m.iloc[-1]["futures_oi_change"]) else 0.0

    if pcr is None or not all(finite(last.get(k)) for k in ["ema_9", "ema_21", "rsi_14", "macd", "macd_signal", "vwap"]):
        return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": "INDICATORS_NOT_READY"}

    bullish = (
        last["ema_9"] > last["ema_21"]
        and last["close"] > last["vwap"]
        and last["macd"] > last["macd_signal"]
        and 50 <= last["rsi_14"] <= 70
        and pcr >= 1.05
        and fut_oi_chg > 0
    )
    bearish = (
        last["ema_9"] < last["ema_21"]
        and last["close"] < last["vwap"]
        and last["macd"] < last["macd_signal"]
        and 30 <= last["rsi_14"] <= 50
        and pcr <= 0.95
        and fut_oi_chg > 0
    )

    if bullish:
        return {"decision": "WATCH_CALL", "bias": "BULLISH", "reason": "ALL_V8_GATES_PASS"}
    if bearish:
        return {"decision": "WATCH_PUT", "bias": "BEARISH", "reason": "ALL_V8_GATES_PASS"}
    return {"decision": "NO_TRADE", "bias": "NEUTRAL", "reason": "NO_CONFLUENCE"}


# ------------------------------------------------------------------------------
# 5. PAPER LEDGER, LIVE P&L SYNC & TRAILING STOP-LOSS
# ------------------------------------------------------------------------------
def init_session_state():
    if "paper_ledger" not in st.session_state:
        st.session_state["paper_ledger"] = pd.DataFrame(columns=PAPER_COLUMNS)
    if "market_data" not in st.session_state:
        st.session_state["market_data"] = None
    if "live_pnl_summary" not in st.session_state:
        st.session_state["live_pnl_summary"] = []


def open_paper_trade(expiry: str, opt_type: str, strike: float, lot_size: int,
                     entry: float, stop: float, target: float, notes: str = "") -> str:
    ledger = st.session_state["paper_ledger"]
    today_str = now_ist().date().isoformat()
    today_rows = ledger[ledger["entry_time_ist"].astype(str).str.startswith(today_str)]
    open_count = int((ledger["status"] == "OPEN").sum())
    realized_pnl = float(pd.to_numeric(today_rows.loc[today_rows["status"] == "CLOSED", "net_pnl"], errors="coerce").fillna(0).sum())

    if len(today_rows) >= CFG.max_trades_per_day:
        raise ValueError("Daily Max Trades limit (3) poori ho chuki hai.")
    if open_count >= CFG.max_open_positions:
        raise ValueError("Pehlan hi 1 OPEN paper trade chal reha hai.")
    if realized_pnl <= -CFG.max_daily_loss_inr:
        raise ValueError(f"Daily Loss Limit (₹{CFG.max_daily_loss_inr}) hit ho gayi hai.")
    if stop >= entry or target <= entry:
        raise ValueError("Stop Entry ton thalle te Target Entry ton uppar hona chahida hai.")

    risk_per_lot = (entry - stop) * lot_size
    lots = int(CFG.max_risk_per_trade_inr // risk_per_lot) if risk_per_lot > 0 else 0
    if lots < 1:
        raise ValueError(f"1 lot da risk ₹{risk_per_lot:.0f} hai jo ₹{CFG.max_risk_per_trade_inr:.0f} limit ton zyada hai.")

    qty = lots * lot_size
    tid = "PAPER-" + stable_hash([time.time_ns(), strike, opt_type])
    row = {c: np.nan for c in PAPER_COLUMNS}
    row.update({
        "trade_id": tid, "entry_time_ist": now_ist().isoformat(), "expiry": expiry,
        "instrument_key": f"NIFTY_{expiry}_{int(strike)}_{opt_type}",
        "option_type": opt_type, "strike": float(strike), "lot_size": int(lot_size),
        "quantity": int(qty), "entry_price": float(entry), "stop_price": float(stop),
        "target_price": float(target), "status": "OPEN", "notes": notes
    })
    st.session_state["paper_ledger"] = pd.concat([ledger, pd.DataFrame([row])], ignore_index=True)
    return tid


def close_paper_trade(trade_id: str, exit_price: float, charges: float = 40.0, reason: str = "MANUAL_EXIT"):
    ledger = st.session_state["paper_ledger"]
    mask = (ledger["trade_id"] == trade_id) & (ledger["status"] == "OPEN")
    if not mask.any():
        raise ValueError("Open trade nahi milya.")
    idx = ledger.index[mask][0]
    entry = float(ledger.at[idx, "entry_price"])
    qty = int(ledger.at[idx, "quantity"])
    gross = (float(exit_price) - entry) * qty
    ledger.at[idx, "exit_price"] = float(exit_price)
    ledger.at[idx, "exit_time_ist"] = now_ist().isoformat()
    ledger.at[idx, "gross_pnl"] = gross
    ledger.at[idx, "estimated_charges"] = float(charges)
    ledger.at[idx, "slippage_cost"] = 0.0
    ledger.at[idx, "net_pnl"] = gross - float(charges)
    ledger.at[idx, "status"] = "CLOSED"
    ledger.at[idx, "exit_reason"] = reason
    st.session_state["paper_ledger"] = ledger


def sync_open_paper_trades(chain: pd.DataFrame) -> list[dict]:
    """Check OPEN trades against live Option Chain: Live P&L, Trailing SL, Auto SL/Target."""
    ledger = st.session_state["paper_ledger"]
    if ledger.empty or chain is None or chain.empty:
        return []

    live_summary = []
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

        # Trailing Stop-Loss
        trailed = False
        if profit_pct >= CFG.trail_trigger_pct:
            new_stop = round(bid * (1.0 - CFG.trail_step_pct / 100.0), 2)
            if new_stop > stop:
                ledger.at[idx, "stop_price"] = new_stop
                stop = new_stop
                trailed = True

        # Auto Exit on SL or Target
        if bid <= stop:
            close_paper_trade(str(trade["trade_id"]), bid, reason="AUTO_PAPER_SL")
            st.toast(f"SL Hit: {trade['trade_id']} closed @ ₹{bid:.2f}", icon="🛑")
        elif bid >= target:
            close_paper_trade(str(trade["trade_id"]), bid, reason="AUTO_PAPER_TARGET")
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
    st.session_state["paper_ledger"] = ledger
    return live_summary


def fetch_and_update_market_data(token: str):
    client = UpstoxReadOnlyClient(token)
    profile = client.get("/v2/user/profile").get("data", {})
    fut_meta = fetch_nearest_nifty_future()
    exp_meta = fetch_nearest_option_expiry(client)

    spot_raw = fetch_intraday_candles(client, CFG.underlying_key, CFG.candle_interval)
    spot_5m = add_indicators_v8(filter_completed_candles(spot_raw, CFG.candle_interval))

    fut_raw = fetch_intraday_candles(client, fut_meta["instrument_key"], CFG.futures_interval)
    fut_1m = filter_completed_candles(fut_raw, CFG.futures_interval)
    fut_5m = resample_futures_oi(fut_1m, target_minutes=CFG.candle_interval)

    chain = fetch_option_chain(client, exp_meta["expiry"])
    spot_ltp = float(spot_5m.iloc[-1]["close"])
    analytics = option_chain_analytics(chain, spot_ltp)
    signal = evaluate_signal_v8(spot_5m, fut_5m, analytics)
    live_summary = sync_open_paper_trades(chain)

    st.session_state["market_data"] = {
        "updated_ist": now_ist().strftime("%H:%M:%S IST"),
        "broker": profile.get("broker", "UPSTOX"),
        "fut_meta": fut_meta,
        "exp_meta": exp_meta,
        "spot_5m": spot_5m,
        "fut_5m": fut_5m,
        "chain": chain,
        "spot_ltp": spot_ltp,
        "analytics": analytics,
        "signal": signal
    }
    st.session_state["live_pnl_summary"] = live_summary


# ------------------------------------------------------------------------------
# 6. STREAMLIT MOBILE-FIRST UI (V8.1)
# ------------------------------------------------------------------------------
st.set_page_config(page_title="NIFTY V8.1 Trading App", page_icon="📈", layout="wide")
init_session_state()

st.title("📈 NIFTY V8.1 — Intraday Desk")
st.caption("Auto-Refresh • Live Paper P&L + Trailing SL • Visual OI Chart • Paper Only")

with st.sidebar:
    st.header("🔐 Upstox Connection")
    token = st.text_input("Access Token (Memory only)", type="password")
    refresh_clicked = st.button("🔄 Fetch Live Market Data", use_container_width=True, type="primary")
    auto_refresh = st.toggle("⏱️ Auto-Refresh (Every 60s)", value=False)
    st.divider()
    st.markdown("**Safety Interlocks**")
    st.success("PAPER TRADING: ON\n\nREAL ORDERS: DISABLED")

if refresh_clicked:
    if not token:
        st.error("Pehlan Sidebar vich Upstox Access Token paste karo.")
    else:
        with st.spinner("Live data fetch ho reha hai..."):
            try:
                fetch_and_update_market_data(token)
                st.toast("Live Data Updated!", icon="✅")
            except Exception as e:
                st.error(f"Error: {e}")


# Non-blocking Auto-Refresh Fragment (Streamlit 1.37+)
def render_main_desk():
    if auto_refresh and token:
        try:
            fetch_and_update_market_data(token)
        except Exception as e:
            st.warning(f"Auto-refresh error: {e}")

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "⛓️ Option Chain", "📝 Paper Trades", "💾 Drive CSV"])
    md = st.session_state["market_data"]
    live_trades = st.session_state["live_pnl_summary"]

    with tab1:
        if not md:
            st.info("Sidebar khol ke Upstox Access Token paste karo te **Fetch Live Market Data** te tap karo.")
        else:
            # Show Live Open Paper Trade Banner if active
            if live_trades:
                for lt in live_trades:
                    st.info(
                        f"**OPEN TRADE:** {lt['contract']} | Entry: ₹{lt['entry']} | "
                        f"Live Bid: ₹{lt['live_bid']} | SL: ₹{lt['stop']} | "
                        f"**Live P&L: ₹{lt['live_pnl']:+,.2f}**"
                    )

            sig = md["signal"]
            an = md["analytics"]
            fut_last = md["fut_5m"].iloc[-1] if not md["fut_5m"].empty else None

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("NIFTY Spot", f"{md['spot_ltp']:.2f}")
            c2.metric("Signal", sig["decision"], sig["bias"])
            c3.metric("ATM PCR", an["atm_pcr"])
            c4.metric("Max Pain", f"{an['max_pain']:.0f}" if an["max_pain"] else "N/A")

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("Resistance (CE OI)", f"{an['resistance']:.0f}" if an["resistance"] else "N/A")
            c6.metric("Support (PE OI)", f"{an['support']:.0f}" if an["support"] else "N/A")
            if fut_last is not None:
                c7.metric("Futures OI (5m)", f"{fut_last['futures_oi']:,.0f}", f"{fut_last['futures_oi_change']:+,.0f}")
            c8.metric("Updated", md["updated_ist"])

            # Interactive Plotly Candlestick + EMA + Daily VWAP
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
            fig.update_layout(xaxis_rangeslider_visible=False, height=420, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if not md:
            st.info("Option Chain dekhan layi pehlan Live Data fetch karo.")
        else:
            st.subheader(f"Expiry: {md['exp_meta']['expiry']} | Lot Size: {md['exp_meta']['lot_size']}")
            spot = md["spot_ltp"]
            near = md["chain"][(md["chain"]["strike"] >= spot - 400) & (md["chain"]["strike"] <= spot + 400)]

            # Visual OI Bar Chart
            chart_mode = st.radio("OI Chart View", ["Total OI", "Today's OI Change"], horizontal=True)
            col_name = "oi" if chart_mode == "Total OI" else "oi_change"
            ce_chart = near[near["option_type"] == "CE"].sort_values("strike")
            pe_chart = near[near["option_type"] == "PE"].sort_values("strike")

            oi_fig = go.Figure()
            oi_fig.add_trace(go.Bar(x=ce_chart["strike"], y=ce_chart[col_name], name="CE (Resistance)", marker_color="#ef5350"))
            oi_fig.add_trace(go.Bar(x=pe_chart["strike"], y=pe_chart[col_name], name="PE (Support)", marker_color="#26a69a"))
            oi_fig.add_vline(x=spot, line_dash="dash", line_color="orange", annotation_text="Spot")
            oi_fig.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(oi_fig, use_container_width=True)

            # Option Chain Table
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

        st.subheader("Paper Trade Entry (Risk-Gated)")
        default_exp = md["exp_meta"]["expiry"] if md else now_ist().date().isoformat()
        default_lot = md["exp_meta"]["lot_size"] if md else 65
        with st.form("paper_entry_form"):
            col_a, col_b, col_c = st.columns(3)
            opt_type = col_a.selectbox("Option Type", ["CE", "PE"])
            strike = col_b.number_input("Strike", value=25000.0, step=50.0)
            lot_size = col_c.number_input("Lot Size", value=int(default_lot), step=1)
            col_d, col_e, col_f = st.columns(3)
            entry_p = col_d.number_input("Entry Price", value=100.0, step=0.5)
            stop_p = col_e.number_input("Stop Loss", value=93.0, step=0.5)
            target_p = col_f.number_input("Target", value=115.0, step=0.5)
            notes = st.text_input("Notes", value="V8.1 Mobile Paper Trade")
            submitted = st.form_submit_button("➕ Open Paper Trade")
            if submitted:
                try:
                    tid = open_paper_trade(default_exp, opt_type, strike, int(lot_size), entry_p, stop_p, target_p, notes)
                    st.success(f"Paper Trade Opened: {tid}")
                except Exception as e:
                    st.error(str(e))

        st.divider()
        st.subheader("Paper Trade Ledger")
        ledger = st.session_state["paper_ledger"]
        if ledger.empty:
            st.info("Haje koi paper trade nahi hai. Tusi 'Drive CSV' tab ton purana ledger upload kar sakde ho.")
        else:
            open_trades = ledger[ledger["status"] == "OPEN"]
            if not open_trades.empty:
                st.markdown("**Close Open Trade Manually**")
                c1, c2, c3 = st.columns([2, 1, 1])
                tid_to_close = c1.selectbox("Select Trade ID", open_trades["trade_id"].tolist())
                exit_p = c2.number_input("Exit Price", value=105.0, step=0.5)
                if c3.button("✅ Close Trade"):
                    close_paper_trade(tid_to_close, exit_p)
                    st.rerun()
            st.dataframe(ledger, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Google Drive CSV Sync (Upload / Download)")
        st.caption("iPhone ton Browse → Google Drive karke apni purani CSV upload karo, te market close te updated file download karke Drive vich save kar lo.")

        uploaded = st.file_uploader("Upload Paper Trades CSV (e.g. v7_paper_trades.csv)", type=["csv"])
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                for col in PAPER_COLUMNS:
                    if col not in df_up.columns:
                        df_up[col] = np.nan
                st.session_state["paper_ledger"] = df_up[PAPER_COLUMNS].copy()
                st.success(f"Loaded {len(df_up)} trades successfully!")
            except Exception as e:
                st.error(f"CSV read error: {e}")

        csv_bytes = st.session_state["paper_ledger"].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Updated Paper Ledger CSV",
            data=csv_bytes,
            file_name=f"v8_paper_trades_{now_ist().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )


if auto_refresh and hasattr(st, "fragment"):
    @st.fragment(run_every=60)
    def live_desk_fragment():
        render_main_desk()
    live_desk_fragment()
else:
    render_main_desk()
