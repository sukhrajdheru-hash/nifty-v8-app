"""
signal_core.py — NIFTY V9.0 PRO Quantitative Signal & Multi-Layer OI Confirmation Engine.
Fixes V8.8 limitations:
1. Futures-Anchored VWAP (never NaN even when Upstox spot index volume == 0).
2. Full 5m + 15m MTF alignment + Supertrend(10,3) + Candlestick Patterns + PDH/PDL & ORB.
3. Multi-Layer OI Confirmation integrated directly into final signal decision:
   - ATM PCR (±500)
   - 3 CE + 3 PE ATM OI Buildup Vote (intraday snapshot delta + day delta fallback)
   - NIFTY Futures 5m OI buildup confirmation
   - Highest Call/Put OI Wall proximity guard
4. Delta-scaled ATR Stop-Loss / Target & Bid-Ask Spread / Theta contract picker.
"""
from __future__ import annotations

import math
from datetime import datetime, time as dt_time
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


def finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def remove_incomplete_candle(df: pd.DataFrame, interval_minutes: int, now_utc: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Drop any candle whose full interval has not yet elapsed (timestamps are candle start times)."""
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
    x = x.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    ref = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    cutoff = ref - pd.Timedelta(minutes=int(interval_minutes))
    return x[x["timestamp"] <= cutoff].reset_index(drop=True)


def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    prev_c = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    hl2 = (df["high"] + df["low"]) / 2.0
    upper = (hl2 + multiplier * atr).to_numpy(dtype=float).copy()
    lower = (hl2 - multiplier * atr).to_numpy(dtype=float).copy()
    close = df["close"].to_numpy(dtype=float)

    n = len(df)
    st_val = np.full(n, np.nan)
    st_dir = np.ones(n, dtype=int)  # 1 = Bullish, -1 = Bearish

    for i in range(1, n):
        if np.isnan(upper[i]) or np.isnan(lower[i]):
            continue
        if not np.isnan(upper[i - 1]):
            upper[i] = upper[i] if (upper[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        if not np.isnan(lower[i - 1]):
            lower[i] = lower[i] if (lower[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]

        prev_d = st_dir[i - 1]
        if prev_d == 1 and close[i] < lower[i]:
            st_dir[i] = -1
        elif prev_d == -1 and close[i] > upper[i]:
            st_dir[i] = 1
        else:
            st_dir[i] = prev_d
        st_val[i] = lower[i] if st_dir[i] == 1 else upper[i]

    return pd.Series(st_val, index=df.index), pd.Series(st_dir, index=df.index)


def adx_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    prev = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus = 100.0 * (plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan))
    minus = 100.0 * (minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan))
    dx = 100.0 * (plus - minus).abs() / (plus + minus).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def indicators(candles: pd.DataFrame, futures_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Computes complete technical indicator suite with Futures-Anchored VWAP.
    Even when Upstox index candles have volume=0, VWAP is anchored to NIFTY Futures volume
    (or equal-weighted session typical price fallback) so it never becomes NaN.
    """
    req = {"timestamp", "open", "high", "low", "close", "volume"}
    if candles is None or candles.empty or not req.issubset(candles.columns):
        missing = sorted(req - set(candles.columns if candles is not None else []))
        raise ValueError(f"Candle data missing columns: {missing}")

    x = candles.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = (
        x.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )
    if x.empty or (x[["open", "high", "low", "close"]] <= 0).any().any() or (x["high"] < x["low"]).any():
        raise ValueError("Invalid OHLC candle data.")

    x["ema_9"] = x["close"].ewm(span=9, adjust=False).mean()
    x["ema_21"] = x["close"].ewm(span=21, adjust=False).mean()
    x["ema_50"] = x["close"].ewm(span=50, adjust=False).mean()
    x["sma_20"] = x["close"].rolling(20, min_periods=20).mean()
    sd = x["close"].rolling(20, min_periods=20).std()
    x["bb_upper"] = x["sma_20"] + 2.0 * sd
    x["bb_lower"] = x["sma_20"] - 2.0 * sd

    d = x["close"].diff()
    gain = d.clip(lower=0).ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    x["rsi_14"] = 100.0 - 100.0 / (1.0 + gain / loss.replace(0, np.nan))
    x.loc[(gain > 0) & (loss == 0), "rsi_14"] = 100.0
    x.loc[(gain == 0) & (loss > 0), "rsi_14"] = 0.0
    x.loc[(gain == 0) & (loss == 0), "rsi_14"] = 50.0

    x["macd"] = x["close"].ewm(span=12, adjust=False).mean() - x["close"].ewm(span=26, adjust=False).mean()
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()

    prev = x["close"].shift(1)
    tr = pd.concat(
        [x["high"] - x["low"], (x["high"] - prev).abs(), (x["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)
    x["atr_14"] = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    x["adx_14"] = adx_series(x, 14)
    x["supertrend"], x["st_dir"] = compute_supertrend(x, 10, 3.0)

    # Session VWAP anchored to NIFTY Futures volume if Spot volume is zero
    eff_vol = x["volume"].where(x["volume"] > 0)
    vwap_src = "SPOT_VOLUME" if eff_vol.notna().any() else "TYPICAL_PRICE_SESSION"
    if futures_df is not None and not futures_df.empty and "volume" in futures_df.columns:
        f_sub = futures_df[["timestamp", "volume"]].copy()
        f_sub["timestamp"] = pd.to_datetime(f_sub["timestamp"], utc=True, errors="coerce")
        f_sub["fut_vol"] = pd.to_numeric(f_sub["volume"], errors="coerce")
        f_sub = f_sub.dropna(subset=["timestamp", "fut_vol"]).sort_values("timestamp")
        if not f_sub.empty:
            merged = pd.merge_asof(
                x[["timestamp"]],
                f_sub[["timestamp", "fut_vol"]],
                on="timestamp",
                direction="nearest",
                tolerance=pd.Timedelta(minutes=15),
            )
            fv = merged["fut_vol"].where(merged["fut_vol"] > 0)
            if fv.notna().any():
                eff_vol = fv.combine_first(eff_vol)
                vwap_src = "FUTURES_VOL_ANCHORED"

    eff_vol = eff_vol.fillna(1.0)
    day = x["timestamp"].dt.tz_convert(IST).dt.date
    tp = (x["high"] + x["low"] + x["close"]) / 3.0
    x["vwap"] = (tp * eff_vol).groupby(day).cumsum() / eff_vol.groupby(day).cumsum()
    x["vwap_source"] = vwap_src
    return x


def resample_futures_oi(df_1m: pd.DataFrame, target_minutes: int = 5) -> pd.DataFrame:
    if df_1m is None or df_1m.empty:
        return pd.DataFrame()
    x = df_1m.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
    for c in ["open", "high", "low", "close", "volume", "oi"]:
        if c in x.columns:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=["timestamp", "open", "close"]).set_index("timestamp").sort_index()
    agg_spec = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "oi" in x.columns:
        agg_spec["oi"] = "last"
    agg = x.resample(f"{int(target_minutes)}min", label="left", closed="left").agg(agg_spec).dropna(subset=["open", "close"]).reset_index()
    if "oi" in agg.columns:
        agg["futures_oi"] = agg["oi"]
        agg["futures_oi_change"] = agg["futures_oi"].diff()
    else:
        agg["futures_oi"] = np.nan
        agg["futures_oi_change"] = np.nan
    return agg


def detect_candlestick_patterns(df: pd.DataFrame) -> dict:
    if df is None or len(df) < 3:
        return {"patterns": ["NONE"], "bias": "NEUTRAL"}
    c0, c1, c2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    o0, h0, l0, cl0 = float(c0["open"]), float(c0["high"]), float(c0["low"]), float(c0["close"])
    o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
    h2, l2 = float(c2["high"]), float(c2["low"])
    body0, body1 = abs(cl0 - o0), abs(cl1 - o1)
    uw0, lw0 = h0 - max(o0, cl0), min(o0, cl0) - l0
    rng0 = max(h0 - l0, 0.01)

    found = []
    if cl1 < o1 and cl0 > o0 and o0 <= cl1 and cl0 >= o1 and body0 > body1:
        found.append("BULLISH_ENGULFING")
    if cl1 > o1 and cl0 < o0 and o0 >= cl1 and cl0 <= o1 and body0 > body1:
        found.append("BEARISH_ENGULFING")
    if body0 > 0 and lw0 >= 2.0 * body0 and uw0 <= 0.35 * body0 and (cl0 - l0) / rng0 >= 0.65:
        found.append("HAMMER")
    if body0 > 0 and uw0 >= 2.0 * body0 and lw0 <= 0.35 * body0 and (h0 - cl0) / rng0 >= 0.65:
        found.append("SHOOTING_STAR")
    if h1 <= h2 and l1 >= l2:
        if cl0 > h1:
            found.append("INSIDE_BAR_BULL_BREAK")
        elif cl0 < l1:
            found.append("INSIDE_BAR_BEAR_BREAK")
        else:
            found.append("INSIDE_BAR_COILING")

    if not found:
        return {"patterns": ["NONE"], "bias": "NEUTRAL"}
    if any(p in {"BULLISH_ENGULFING", "HAMMER", "INSIDE_BAR_BULL_BREAK"} for p in found):
        bias = "BULLISH"
    elif any(p in {"BEARISH_ENGULFING", "SHOOTING_STAR", "INSIDE_BAR_BEAR_BREAK"} for p in found):
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"
    return {"patterns": found, "bias": bias}


def compute_orb_levels(df5: pd.DataFrame) -> Optional[dict]:
    if df5 is None or df5.empty:
        return None
    ts = pd.to_datetime(df5["timestamp"], utc=True, errors="coerce").dt.tz_convert(IST)
    last_day = ts.dt.date.max()
    orb = df5[(ts.dt.date == last_day) & (ts.dt.time >= dt_time(9, 15)) & (ts.dt.time < dt_time(9, 30))]
    if orb.empty:
        return None
    return {
        "date": str(last_day),
        "orb_high": round(float(orb["high"].max()), 2),
        "orb_low": round(float(orb["low"].min()), 2),
    }


def classify_oi_buildup(oi_chg: float, px_chg: float) -> str:
    if not finite(oi_chg) or not finite(px_chg):
        return "INSUFFICIENT_DATA"
    if oi_chg > 0 and px_chg > 0:
        return "LONG_BUILDUP"
    if oi_chg > 0 and px_chg < 0:
        return "SHORT_BUILDUP"
    if oi_chg < 0 and px_chg > 0:
        return "SHORT_COVERING"
    if oi_chg < 0 and px_chg < 0:
        return "LONG_UNWINDING"
    return "NEUTRAL"


def compute_oi_confirmation(
    chain: Optional[pd.DataFrame],
    spot: float,
    prev_chain: Optional[pd.DataFrame] = None,
    fut_5m: Optional[pd.DataFrame] = None,
    band: int = 500,
) -> dict:
    """
    Computes multi-layer OI confirmation:
    1. ATM PCR (±500 strikes)
    2. 3 CE (at/above ATM) + 3 PE (at/below ATM) OI buildup vote
    3. Highest Call OI (Resistance wall) & Put OI (Support wall) + Max Pain
    4. NIFTY Futures 5m OI change
    """
    if chain is None or chain.empty or not finite(spot):
        return {
            "available": False,
            "pcr": np.nan,
            "vote_bias": "UNAVAILABLE",
            "basis": "NO_CHAIN",
            "bullish_ce": 0,
            "bullish_pe": 0,
            "bearish_ce": 0,
            "bearish_pe": 0,
            "call_wall": np.nan,
            "put_wall": np.nan,
            "max_pain": np.nan,
            "fut_oi_change": np.nan,
            "six_table": pd.DataFrame(),
        }

    x = chain.copy()
    if "price_change" not in x.columns:
        if "prev_close" in x.columns:
            x["price_change"] = pd.to_numeric(x["ltp"], errors="coerce") - pd.to_numeric(x["prev_close"], errors="coerce")
        else:
            x["price_change"] = np.nan
    if "oi_change" not in x.columns:
        x["oi_change"] = pd.to_numeric(x["oi"], errors="coerce") - pd.to_numeric(x["prev_oi"], errors="coerce")

    band_df = x[x["strike"].between(spot - band, spot + band)]
    ce_oi = band_df.loc[band_df["option_type"] == "CE", "oi"].sum()
    pe_oi = band_df.loc[band_df["option_type"] == "PE", "oi"].sum()
    pcr = round(float(pe_oi / ce_oi), 3) if ce_oi > 0 else np.nan

    ce_all = x[x["option_type"] == "CE"].groupby("strike")["oi"].sum()
    pe_all = x[x["option_type"] == "PE"].groupby("strike")["oi"].sum()
    call_wall = float(ce_all.idxmax()) if not ce_all.empty else np.nan
    put_wall = float(pe_all.idxmax()) if not pe_all.empty else np.nan

    strikes = sorted(set(ce_all.index).union(set(pe_all.index)))
    max_pain = np.nan
    if strikes:
        c_idx, p_idx = ce_all.index.to_numpy(), pe_all.index.to_numpy()
        pain = {
            s: (np.maximum(s - c_idx, 0) * ce_all.values).sum() + (np.maximum(p_idx - s, 0) * pe_all.values).sum()
            for s in strikes
        }
        max_pain = float(min(pain, key=pain.get))

    atm = float(min(strikes, key=lambda z: abs(z - spot))) if strikes else spot
    ce3 = x[(x["option_type"] == "CE") & (x["strike"] >= atm)].sort_values("strike").head(3).copy()
    pe3 = x[(x["option_type"] == "PE") & (x["strike"] <= atm)].sort_values("strike", ascending=False).head(3).copy()
    six = pd.concat([ce3, pe3], ignore_index=True)

    six["eval_oi_chg"] = six["oi_change"]
    six["eval_px_chg"] = six["price_change"]
    used_snap = False
    if prev_chain is not None and not prev_chain.empty:
        m = six.merge(
            prev_chain[["strike", "option_type", "oi", "ltp"]],
            on=["strike", "option_type"],
            how="left",
            suffixes=("", "_snap"),
        )
        if m["oi_snap"].notna().all() and (m["oi"] != m["oi_snap"]).any():
            six["eval_oi_chg"] = m["oi"] - m["oi_snap"]
            six["eval_px_chg"] = m["ltp"] - m["ltp_snap"]
            used_snap = True

    six["position"] = [classify_oi_buildup(o, p) for o, p in zip(six["eval_oi_chg"], six["eval_px_chg"])]
    ce_r = six[six["option_type"] == "CE"]
    pe_r = six[six["option_type"] == "PE"]

    b_ce = int(ce_r["position"].isin(["LONG_BUILDUP", "SHORT_COVERING"]).sum())
    b_pe = int(pe_r["position"].isin(["SHORT_BUILDUP", "LONG_UNWINDING"]).sum())
    s_ce = int(ce_r["position"].isin(["SHORT_BUILDUP", "LONG_UNWINDING"]).sum())
    s_pe = int(pe_r["position"].isin(["LONG_BUILDUP", "SHORT_COVERING"]).sum())

    if b_ce >= 2 and b_pe >= 2:
        vote_bias = "BULLISH"
    elif s_ce >= 2 and s_pe >= 2:
        vote_bias = "BEARISH"
    else:
        vote_bias = "MIXED"

    fut_oi_chg = np.nan
    if fut_5m is not None and not fut_5m.empty and "futures_oi_change" in fut_5m.columns:
        val = fut_5m.iloc[-1]["futures_oi_change"]
        if finite(val):
            fut_oi_chg = float(val)

    cols = [c for c in ["option_type", "strike", "ltp", "delta", "eval_oi_chg", "eval_px_chg", "position"] if c in six.columns]
    return {
        "available": True,
        "atm": atm,
        "pcr": pcr,
        "vote_bias": vote_bias,
        "basis": "LIVE_INTRADAY_SNAPSHOT" if used_snap else "DAY_OI_VS_PREV_CLOSE",
        "bullish_ce": b_ce,
        "bullish_pe": b_pe,
        "bearish_ce": s_ce,
        "bearish_pe": s_pe,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "max_pain": max_pain,
        "fut_oi_change": fut_oi_chg,
        "six_table": six[cols],
    }


def analyze_atm_writer_buyer_dominance(
    chain: Optional[pd.DataFrame],
    spot: float,
    prev_chain: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Analyzes exact ATM and surrounding (±100 pts) strikes to determine:
    1. Exact ATM Strike (turns ITM immediately on a small favourable move, Delta ~0.48-0.55).
    2. Where Put Writers vs. Call Writers are stronger (OI + OI Change + Price direction).
    3. Where Call Buyers vs. Put Buyers are stronger (Volume + Long Buildup / Short Covering).
    """
    if chain is None or chain.empty or not finite(spot):
        return {"available": False, "atm_strike": None, "atm_bias": "UNAVAILABLE", "table": pd.DataFrame(), "summary": "No chain data"}

    x = chain.copy()
    for col in ["strike", "ltp", "prev_close", "oi", "prev_oi", "volume", "delta", "bid_price", "ask_price"]:
        if col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce")
        else:
            x[col] = np.nan

    x["eval_oi_chg"] = x["oi"] - x["prev_oi"]
    x["eval_px_chg"] = x["ltp"] - x["prev_close"]

    if prev_chain is not None and not prev_chain.empty:
        m = x.merge(
            prev_chain[["strike", "option_type", "oi", "ltp"]],
            on=["strike", "option_type"],
            how="left",
            suffixes=("", "_snap"),
        )
        if m["oi_snap"].notna().any() and (m["oi"] != m["oi_snap"]).any():
            x["eval_oi_chg"] = m["oi"] - m["oi_snap"]
            x["eval_px_chg"] = m["ltp"] - m["ltp_snap"]

    strikes = sorted(x["strike"].dropna().unique())
    if not strikes:
        return {"available": False, "atm_strike": None, "atm_bias": "UNAVAILABLE", "table": pd.DataFrame(), "summary": "No strikes"}

    # Exact ATM strike (nearest 50-pt strike to spot)
    atm_strike = float(min(strikes, key=lambda z: abs(z - spot)))
    band_strikes = [s for s in strikes if abs(s - atm_strike) <= 100.0]

    rows = []
    for s in band_strikes:
        ce_s = x[(x["strike"] == s) & (x["option_type"] == "CE")]
        pe_s = x[(x["strike"] == s) & (x["option_type"] == "PE")]
        if ce_s.empty or pe_s.empty:
            continue
        cr = ce_s.iloc[0]
        pr = pe_s.iloc[0]

        ce_oi = float(cr["oi"] or 0.0)
        pe_oi = float(pr["oi"] or 0.0)
        ce_oic = float(cr["eval_oi_chg"] or 0.0)
        pe_oic = float(pr["eval_oi_chg"] or 0.0)
        ce_pxc = float(cr["eval_px_chg"] or 0.0)
        pe_pxc = float(pr["eval_px_chg"] or 0.0)
        ce_vol = float(cr["volume"] or 0.0)
        pe_vol = float(pr["volume"] or 0.0)

        ce_pos = classify_oi_buildup(ce_oic, ce_pxc)
        pe_pos = classify_oi_buildup(pe_oic, pe_pxc)

        # Bullish dominance: Put Writers adding (SHORT_BUILDUP on PE) or Call Writers trapped (SHORT_COVERING on CE)
        # Bearish dominance: Call Writers adding (SHORT_BUILDUP on CE) or Put Writers trapped (SHORT_COVERING on PE)
        bull_pts = 0
        bear_pts = 0
        if pe_oi > ce_oi * 1.05:
            bull_pts += 1
        elif ce_oi > pe_oi * 1.05:
            bear_pts += 1

        if pe_pos == "SHORT_BUILDUP":
            bull_pts += 2  # Put writers aggressively writing floor
        elif pe_pos in ("LONG_BUILDUP", "SHORT_COVERING"):
            bear_pts += 2  # Put buyers active or Put writers trapped

        if ce_pos == "SHORT_BUILDUP":
            bear_pts += 2  # Call writers aggressively writing ceiling
        elif ce_pos in ("LONG_BUILDUP", "SHORT_COVERING"):
            bull_pts += 2  # Call buyers active or Call writers trapped

        if ce_vol > 0 or pe_vol > 0:
            if ce_vol > pe_vol * 1.10 and ce_pxc > 0:
                bull_pts += 1
            elif pe_vol > ce_vol * 1.10 and pe_pxc > 0:
                bear_pts += 1

        if bull_pts >= bear_pts + 2:
            verdict = "PUT_WRITERS_DOMINANT (BULLISH)"
        elif bear_pts >= bull_pts + 2:
            verdict = "CALL_WRITERS_DOMINANT (BEARISH)"
        else:
            verdict = "BALANCED / FIGHT"

        rows.append({
            "Strike": int(s),
            "Type": "ATM (Exact)" if s == atm_strike else ("ITM_CE/OTM_PE" if s < spot else "OTM_CE/ITM_PE"),
            "CE_OI": int(ce_oi),
            "PE_OI": int(pe_oi),
            "CE_Flow": ce_pos,
            "PE_Flow": pe_pos,
            "CE_Vol": int(ce_vol),
            "PE_Vol": int(pe_vol),
            "Writer_Buyer_Verdict": verdict,
            "_bull_pts": bull_pts,
            "_bear_pts": bear_pts,
        })

    tbl = pd.DataFrame(rows)
    if tbl.empty:
        return {"available": False, "atm_strike": atm_strike, "atm_bias": "UNAVAILABLE", "table": tbl, "summary": "Empty strike band"}

    atm_row = tbl[tbl["Strike"] == int(atm_strike)].iloc[0]
    tot_bull = int(tbl["_bull_pts"].sum())
    tot_bear = int(tbl["_bear_pts"].sum())

    if atm_row["_bull_pts"] > atm_row["_bear_pts"] and tot_bull >= tot_bear + 2:
        atm_bias = "BULLISH"
        summary = f"ATM {int(atm_strike)}: Put Writers & Call Buyers dominant ({tot_bull} vs {tot_bear})"
    elif atm_row["_bear_pts"] > atm_row["_bull_pts"] and tot_bear >= tot_bull + 2:
        atm_bias = "BEARISH"
        summary = f"ATM {int(atm_strike)}: Call Writers & Put Buyers dominant ({tot_bear} vs {tot_bull})"
    else:
        atm_bias = "MIXED"
        summary = f"ATM {int(atm_strike)}: Writers/Buyers balanced ({tot_bull} vs {tot_bear}) — wait for clear edge"

    return {
        "available": True,
        "atm_strike": atm_strike,
        "atm_bias": atm_bias,
        "summary": summary,
        "table": tbl.drop(columns=["_bull_pts", "_bear_pts"]),
    }


def signal_engine(
    df5: pd.DataFrame,
    df15: pd.DataFrame,
    chain: Optional[pd.DataFrame] = None,
    prev_chain: Optional[pd.DataFrame] = None,
    fut_5m: Optional[pd.DataFrame] = None,
    require_oi_confirmation: bool = True,
    vix: Optional[float] = None,
    breadth_advances: Optional[int] = None,
    breadth_declines: Optional[int] = None,
) -> dict:
    """
    V9.2 PRO Institutional-Grade Confluence Signal Engine.
    Eliminates false/spam signals by requiring ALL of:
    1. 5m + 15m MTF Trend Alignment >= 9/10 (EMA9, EMA21, Futures-Anchored VWAP, Supertrend(10,3), MACD, RSI).
    2. Strong Trend Momentum: 5m ADX-14 >= 20.0 and 15m ADX-14 >= 16.0 (blocks choppy sideways markets).
    3. No opposing Candlestick reversal pattern on 5m or 15m.
    4. Multi-Layer OI Confirmation:
       - ATM PCR (>= 1.03 for Call, <= 0.97 for Put)
       - 3+3 ATM OI Buildup Vote aligned
       - ATM Strike Writer & Buyer Dominance aligned (Put Writers / Call Buyers for Call; Call Writers / Put Buyers for Put)
       - At least 50 points clear runway before opposing Call/Put OI Wall.
    """
    spot_prelim = float(pd.to_numeric(df5["close"], errors="coerce").dropna().iloc[-1]) if (df5 is not None and not df5.empty) else np.nan
    oi_info = compute_oi_confirmation(chain, spot_prelim, prev_chain=prev_chain, fut_5m=fut_5m)
    strike_dom = analyze_atm_writer_buyer_dominance(chain, spot_prelim, prev_chain=prev_chain)

    if len(df5) < 22 or len(df15) < 10:
        return {
            "decision": "NO TRADE",
            "quality": "INSUFFICIENT DATA",
            "score": 0,
            "reasons": [f"Warm-up in progress: 5m={len(df5)}/22, 15m={len(df15)}/10 completed candles."],
            "oi": oi_info,
            "strike_dominance": strike_dom,
        }

    a = indicators(df5, futures_df=fut_5m)
    b = indicators(df15, futures_df=fut_5m)
    x = a.iloc[-1]
    y = b.iloc[-1]
    bar_ts_iso = pd.to_datetime(x["timestamp"], utc=True).isoformat()

    required = [
        x.ema_9, x.ema_21, x.rsi_14, x.macd, x.macd_signal, x.atr_14, x.vwap, x.adx_14,
        y.ema_9, y.ema_21, y.macd, y.macd_signal, y.vwap, y.adx_14,
    ]
    if any(pd.isna(v) for v in required):
        return {
            "decision": "NO TRADE",
            "quality": "INDICATORS NOT READY",
            "score": 0,
            "bar_ts": bar_ts_iso,
            "reasons": ["Indicator warm-up or missing values."],
            "oi": oi_info,
            "strike_dominance": strike_dom,
        }

    spot = float(x.close)
    pat_5m = detect_candlestick_patterns(a)
    pat_15m = detect_candlestick_patterns(b)

    if vix is not None and finite(vix) and (float(vix) < 8.5 or float(vix) > 30.0):
        return {
            "decision": "NO TRADE",
            "quality": "EXTREME VIX",
            "score": 0,
            "bar_ts": bar_ts_iso,
            "reasons": [f"India VIX ({vix}) outside safe option-buying regime (8.5–30.0)."],
            "oi": oi_info,
            "strike_dominance": strike_dom,
        }

    # Strict ADX trend strength gate (5m ADX >= 20, 15m ADX >= 16)
    if float(x.adx_14) < 20.0 or float(y.adx_14) < 16.0:
        return {
            "decision": "NO TRADE",
            "quality": "WEAK TREND / CHOPPY",
            "score": 0,
            "bar_ts": bar_ts_iso,
            "reasons": [f"Trend strength insufficient (5m ADX={x.adx_14:.1f} < 20 or 15m ADX={y.adx_14:.1f} < 16); avoiding fake breakout."],
            "oi": oi_info,
            "strike_dominance": strike_dom,
        }

    bull_reasons = []
    bear_reasons = []

    price_checks = [
        (x.close > x.ema_21, "5m close above EMA21", "5m close below EMA21"),
        (x.ema_9 > x.ema_21, "5m EMA9 above EMA21", "5m EMA9 below EMA21"),
        (x.close > x.vwap, f"5m above VWAP ({x.vwap_source})", f"5m below VWAP ({x.vwap_source})"),
        (int(x.st_dir) == 1, "5m Supertrend bullish", "5m Supertrend bearish"),
        (x.macd > x.macd_signal, "5m MACD bullish", "5m MACD bearish"),
        (52.0 <= x.rsi_14 <= 70.0, "5m RSI strong bullish (52-70)", "5m RSI bearish/weak"),
        (y.close > y.ema_21, "15m close above EMA21", "15m close below EMA21"),
        (y.ema_9 > y.ema_21, "15m EMA9 above EMA21", "15m EMA9 below EMA21"),
        (int(y.st_dir) == 1, "15m Supertrend bullish", "15m Supertrend bearish"),
        (y.macd > y.macd_signal, "15m MACD bullish", "15m MACD bearish"),
    ]
    for ok, br, rr in price_checks:
        if ok:
            bull_reasons.append(br)
        else:
            bear_reasons.append(rr)

    bull_score = sum([
        x.close > x.ema_21, x.ema_9 > x.ema_21, x.close > x.vwap, int(x.st_dir) == 1,
        x.macd > x.macd_signal, 52.0 <= x.rsi_14 <= 70.0,
        y.close > y.ema_21, y.ema_9 > y.ema_21, int(y.st_dir) == 1, y.macd > y.macd_signal,
    ])
    bear_score = sum([
        x.close < x.ema_21, x.ema_9 < x.ema_21, x.close < x.vwap, int(x.st_dir) == -1,
        x.macd < x.macd_signal, 30.0 <= x.rsi_14 <= 48.0,
        y.close < y.ema_21, y.ema_9 < y.ema_21, int(y.st_dir) == -1, y.macd < y.macd_signal,
    ])

    # Layer 2: Integrated Multi-Layer OI + Strike Writer/Buyer Dominance Confirmation
    oi_bull_ok = True
    oi_bear_ok = True
    oi_block_notes = []
    if oi_info["available"]:
        pcr = oi_info["pcr"]
        vb = oi_info["vote_bias"]
        cw = oi_info["call_wall"]
        pw = oi_info["put_wall"]
        foi = oi_info["fut_oi_change"]
        dom_bias = strike_dom.get("atm_bias", "MIXED")

        pcr_bull = finite(pcr) and pcr >= 1.03
        pcr_bear = finite(pcr) and pcr <= 0.97
        vote_bull = vb == "BULLISH"
        vote_bear = vb == "BEARISH"
        dom_bull = (not strike_dom.get("available")) or (dom_bias == "BULLISH")
        dom_bear = (not strike_dom.get("available")) or (dom_bias == "BEARISH")
        fut_ok = (not finite(foi)) or (foi >= 0)
        # Require at least 50 pts runway before opposing OI Wall
        wall_bull_ok = (not finite(cw)) or (spot <= cw - 50.0)
        wall_bear_ok = (not finite(pw)) or (spot >= pw + 50.0)

        oi_bull_ok = pcr_bull and vote_bull and dom_bull and fut_ok and wall_bull_ok
        oi_bear_ok = pcr_bear and vote_bear and dom_bear and fut_ok and wall_bear_ok

        if not pcr_bull:
            oi_block_notes.append(f"PCR {pcr} < 1.03")
        if not vote_bull:
            oi_block_notes.append(f"3+3 OI Vote={vb}")
        if not dom_bull:
            oi_block_notes.append(f"ATM Writers/Buyers={dom_bias}")
        if not wall_bull_ok:
            oi_block_notes.append(f"Too close to Call Wall {int(cw)}")

        if pcr_bull:
            bull_reasons.append(f"ATM PCR bullish ({pcr:.2f} >= 1.03)")
        if pcr_bear:
            bear_reasons.append(f"ATM PCR bearish ({pcr:.2f} <= 0.97)")
        if vote_bull:
            bull_reasons.append(f"3+3 ATM OI Vote BULLISH (CE:{oi_info['bullish_ce']}/3, PE:{oi_info['bullish_pe']}/3)")
        if vote_bear:
            bear_reasons.append(f"3+3 ATM OI Vote BEARISH (CE:{oi_info['bearish_ce']}/3, PE:{oi_info['bearish_pe']}/3)")
        if strike_dom.get("available"):
            if dom_bias == "BULLISH":
                bull_reasons.append(strike_dom["summary"])
            elif dom_bias == "BEARISH":
                bear_reasons.append(strike_dom["summary"])
    elif require_oi_confirmation:
        return {
            "decision": "NO TRADE",
            "quality": "OI DATA REQUIRED",
            "score": max(bull_score, bear_score),
            "bar_ts": bar_ts_iso,
            "reasons": ["Option chain OI data is required for V9.2 OI-confirmed signals."],
            "oi": oi_info,
            "strike_dominance": strike_dom,
        }

    # Layer 3: Optional NIFTY 50 Stock Breadth Gate
    if breadth_advances is not None and breadth_declines is not None and (breadth_advances + breadth_declines) >= 30:
        if breadth_declines >= 35:
            oi_bull_ok = False
        if breadth_advances >= 35:
            oi_bear_ok = False

    # Block if opposing reversal candle just formed
    opp_bear_candle = (pat_5m["bias"] == "BEARISH") or (pat_15m["bias"] == "BEARISH")
    opp_bull_candle = (pat_5m["bias"] == "BULLISH") or (pat_15m["bias"] == "BULLISH")

    # High-Conviction BUY CALL Gate (>= 9/10 MTF + No Bearish Candle + Full OI & ATM Writer Dominance)
    if bull_score >= 9 and bear_score <= 1 and 52.0 <= float(x.rsi_14) <= 70.0:
        if opp_bear_candle:
            return {
                "decision": "NO TRADE",
                "quality": "REVERSAL CANDLE WARNING",
                "score": bull_score,
                "bar_ts": bar_ts_iso,
                "reasons": bull_reasons + [f"Blocked by bearish reversal pattern: 5m={pat_5m['patterns']}, 15m={pat_15m['patterns']}"],
                "oi": oi_info,
                "strike_dominance": strike_dom,
            }
        if require_oi_confirmation and not oi_bull_ok:
            return {
                "decision": "NO TRADE",
                "quality": "PRICE BULLISH / OI NOT CONFIRMED",
                "score": bull_score,
                "bar_ts": bar_ts_iso,
                "reasons": bull_reasons + [f"Blocked by OI/Writer gate: {', '.join(oi_block_notes)}"],
                "oi": oi_info,
                "strike_dominance": strike_dom,
            }
        return {
            "decision": "BUY CALL",
            "quality": "VERIFIED INSTITUTIONAL CONFLUENCE (MTF + OI + ATM WRITERS)",
            "score": bull_score,
            "bar_ts": bar_ts_iso,
            "reasons": bull_reasons,
            "underlying_entry": spot,
            "underlying_atr": float(x.atr_14),
            "invalidation": round(spot - 1.2 * float(x.atr_14), 2),
            "target_underlying": round(spot + 2.0 * float(x.atr_14), 2),
            "oi": oi_info,
            "strike_dominance": strike_dom,
            "patterns_5m": pat_5m["patterns"],
            "patterns_15m": pat_15m["patterns"],
        }

    # High-Conviction BUY PUT Gate (>= 9/10 MTF + No Bullish Candle + Full OI & ATM Writer Dominance)
    if bear_score >= 9 and bull_score <= 1 and 30.0 <= float(x.rsi_14) <= 48.0:
        if opp_bull_candle:
            return {
                "decision": "NO TRADE",
                "quality": "REVERSAL CANDLE WARNING",
                "score": bear_score,
                "bar_ts": bar_ts_iso,
                "reasons": bear_reasons + [f"Blocked by bullish reversal pattern: 5m={pat_5m['patterns']}, 15m={pat_15m['patterns']}"],
                "oi": oi_info,
                "strike_dominance": strike_dom,
            }
        if require_oi_confirmation and not oi_bear_ok:
            return {
                "decision": "NO TRADE",
                "quality": "PRICE BEARISH / OI NOT CONFIRMED",
                "score": bear_score,
                "bar_ts": bar_ts_iso,
                "reasons": bear_reasons + [f"Blocked by OI/Writer gate: PCR={oi_info.get('pcr')}, Vote={oi_info.get('vote_bias')}, ATM={strike_dom.get('atm_bias')}"],
                "oi": oi_info,
                "strike_dominance": strike_dom,
            }
        return {
            "decision": "BUY PUT",
            "quality": "VERIFIED INSTITUTIONAL CONFLUENCE (MTF + OI + ATM WRITERS)",
            "score": bear_score,
            "bar_ts": bar_ts_iso,
            "reasons": bear_reasons,
            "underlying_entry": spot,
            "underlying_atr": float(x.atr_14),
            "invalidation": round(spot + 1.2 * float(x.atr_14), 2),
            "target_underlying": round(spot - 2.0 * float(x.atr_14), 2),
            "oi": oi_info,
            "strike_dominance": strike_dom,
            "patterns_5m": pat_5m["patterns"],
            "patterns_15m": pat_15m["patterns"],
        }

    return {
        "decision": "NO TRADE",
        "quality": "MIXED / WAITING FOR 9+ CONFLUENCE",
        "score": max(bull_score, bear_score),
        "bar_ts": bar_ts_iso,
        "reasons": ["Waiting for >= 9/10 MTF + OI + ATM Writer alignment."],
        "oi": oi_info,
        "strike_dominance": strike_dom,
        "patterns_5m": pat_5m["patterns"],
        "patterns_15m": pat_15m["patterns"],
    }


def candidate_picker(
    chain: pd.DataFrame,
    spot: float,
    side: str,
    lot_size: int,
    risk_budget: float,
    max_spread: float,
    underlying_stop: Optional[float] = None,
    underlying_target: Optional[float] = None,
    underlying_entry: Optional[float] = None,
    now_dt: Optional[datetime] = None,
) -> Optional[dict]:
    """
    Picks the EXACT ATM Strike (nearest 50-pt strike to Spot, Delta ~0.48-0.55) so that
    as soon as NIFTY moves in your favour, the contract immediately becomes In-The-Money (ITM)
    with maximum Delta acceleration and minimal Theta decay. Never picks far OTM strikes.
    """
    if chain is None or chain.empty or not finite(spot) or int(lot_size) <= 0:
        return None
    if underlying_stop is None or underlying_target is None or underlying_entry is None:
        return None

    x = chain[(chain["option_type"] == side) & (chain["ltp"] >= 10.0) & (chain["oi"] > 0)].copy()
    if x.empty:
        return None

    x["bid_eff"] = np.where((x["bid_price"].notna()) & (x["bid_price"] > 0), x["bid_price"], x["ltp"])
    x["ask_eff"] = np.where((x["ask_price"].notna()) & (x["ask_price"] >= x["bid_eff"]) & (x["ask_price"] > 0), x["ask_price"], x["ltp"])
    x["spread_pct"] = np.where(
        (x["bid_price"].notna()) & (x["bid_price"] > 0) & (x["ask_price"].notna()) & (x["ask_price"] >= x["bid_price"]),
        (x["ask_price"] - x["bid_price"]) / ((x["ask_price"] + x["bid_price"]) / 2.0) * 100.0,
        0.0,
    )

    # Strictly restrict to Exact ATM or 1-step ITM (within 60 points of Spot) so it converts to ITM immediately!
    if side == "CE":
        near = x[x["strike"].between(spot - 60.0, spot + 35.0)].copy()
    else:
        near = x[x["strike"].between(spot - 35.0, spot + 60.0)].copy()

    if near.empty:
        near = x[x["strike"].sub(spot).abs() <= 100.0].copy()
    if near.empty:
        near = x.copy()

    if "delta" in near.columns and near["delta"].notna().any() and (near["delta"].abs() > 0).any():
        near["delta_abs"] = near["delta"].abs()
    else:
        near["delta_abs"] = 0.50

    ref_now = now_dt or datetime.now(IST)
    near["atm_distance"] = near["strike"].sub(spot).abs()
    # Sort strictly by closest to Exact ATM first (never jumping to +100 OTM!)
    near = near.sort_values(["atm_distance", "oi"], ascending=[True, False])

    selected_row = None
    for _, r in near.iterrows():
        entry_tmp = float(r["ask_eff"])
        if str(r.get("expiry", "")) == ref_now.date().isoformat() and ref_now.time() >= dt_time(14, 0):
            if "theta" in r and finite(r["theta"]) and entry_tmp > 0 and (abs(float(r["theta"])) / entry_tmp) > 0.08:
                continue
        selected_row = r
        break

    if selected_row is None:
        selected_row = near.iloc[0]

    r = selected_row
    strike_val = float(r["strike"])
    entry = float(r["ask_eff"])
    delta_abs = float(r["delta_abs"]) if finite(r["delta_abs"]) and float(r["delta_abs"]) > 0 else 0.50

    # Calculate exact points needed for this ATM option to become In-The-Money (ITM)
    if side == "CE":
        pts_to_itm = max(0.0, round(strike_val - spot, 1))
        moneyness = "ALREADY ITM" if spot > strike_val else f"ATM (+{pts_to_itm:.0f} pts to ITM)"
    else:
        pts_to_itm = max(0.0, round(spot - strike_val, 1))
        moneyness = "ALREADY ITM" if spot < strike_val else f"ATM (-{pts_to_itm:.0f} pts to ITM)"

    stop_distance = abs(float(underlying_entry) - float(underlying_stop)) * delta_abs
    target_distance = abs(float(underlying_target) - float(underlying_entry)) * delta_abs
    stop = max(round(entry * 0.75, 2), round(entry - stop_distance, 2))
    if stop >= entry:
        stop = round(entry - max(4.0, entry * 0.10), 2)
    target = round(entry + max(target_distance, (entry - stop) * 1.8), 2)

    sl_pts = round(entry - stop, 2)
    tgt_pts = round(target - entry, 2)
    per_lot = round(sl_pts * int(lot_size), 2)
    reward_per_lot = round(tgt_pts * int(lot_size), 2)
    within_budget = (per_lot > 0) and (per_lot <= float(risk_budget))
    lots = max(1, int(float(risk_budget) // per_lot)) if within_budget else 1

    out = {k: (None if pd.isna(v) else v) for k, v in r.to_dict().items()}
    out.update({
        "instrument_key": str(r.get("instrument_key") or f"NIFTY_{r.get('expiry', '')}_{int(strike_val)}_{side}"),
        "entry_reference": round(entry, 2),
        "stop_reference": round(stop, 2),
        "target_reference": round(target, 2),
        "sl_points": sl_pts,
        "target_points": tgt_pts,
        "moneyness_label": moneyness,
        "pts_to_itm": pts_to_itm,
        "lot_size": int(lot_size),
        "recommended_lots": int(lots),
        "recommended_qty": int(lots * int(lot_size)),
        "risk_per_lot_est": per_lot,
        "reward_per_lot_est": reward_per_lot,
        "total_risk_est": round(per_lot * lots, 2),
        "within_risk_budget": bool(within_budget),
        "risk_note": (
            "OK (Within Risk Budget)"
            if within_budget
            else f"1-Lot ATR Risk is ₹{per_lot:.0f} (above your ₹{float(risk_budget):.0f} Sidebar limit)"
        ),
        "method": "Exact ATM-to-ITM Strike + Delta-scaled ATR SL/Target",
    })
    return out


def compute_live_futures_vwap(
    fut_5m: Optional[pd.DataFrame] = None,
    live_fut_tick: Optional[dict] = None,
) -> dict:
    """
    Computes live session VWAP for the Current Month NIFTY Futures contract.
    Uses exchange ATP (average_price) when live tick provides it, or updates today's
    cumulative (TP * Volume) with the latest live tick price & volume so VWAP moves
    in real time on every tick.
    """
    base_vwap = np.nan
    cum_pv = 0.0
    cum_vol = 0.0
    last_fut_ltp = np.nan

    if fut_5m is not None and not fut_5m.empty and {"timestamp", "high", "low", "close", "volume"}.issubset(fut_5m.columns):
        x = fut_5m.copy()
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
        x = x.dropna(subset=["timestamp"]).sort_values("timestamp")
        if not x.empty:
            today_ist = x["timestamp"].dt.tz_convert(IST).dt.date.max()
            day_df = x[x["timestamp"].dt.tz_convert(IST).dt.date == today_ist].copy()
            if not day_df.empty:
                tp = (pd.to_numeric(day_df["high"], errors="coerce") + pd.to_numeric(day_df["low"], errors="coerce") + pd.to_numeric(day_df["close"], errors="coerce")) / 3.0
                vol = pd.to_numeric(day_df["volume"], errors="coerce").fillna(0.0)
                cum_pv = float((tp * vol).sum())
                cum_vol = float(vol.sum())
                if cum_vol > 0:
                    base_vwap = cum_pv / cum_vol
                last_fut_ltp = float(pd.to_numeric(day_df["close"], errors="coerce").dropna().iloc[-1])

    live_vwap = base_vwap
    source = "FUT_CANDLES_VWAP"

    if isinstance(live_fut_tick, dict):
        t_ltp = float(live_fut_tick.get("ltp") or 0.0)
        t_atp = float(live_fut_tick.get("atp") or 0.0)
        t_vol = float(live_fut_tick.get("volume") or 0.0)
        if t_ltp > 0:
            last_fut_ltp = t_ltp
        if t_atp > 0:
            live_vwap = t_atp
            source = "EXCHANGE_LIVE_ATP_VWAP"
        elif t_ltp > 0 and cum_vol > 0:
            if t_vol > cum_vol:
                live_vwap = (cum_pv + t_ltp * (t_vol - cum_vol)) / t_vol
                source = "TICK_UPDATED_VWAP"
            else:
                live_vwap = (cum_pv + t_ltp) / (cum_vol + 1.0)
                source = "LIVE_BLENDED_VWAP"
        elif t_ltp > 0 and not finite(live_vwap):
            live_vwap = t_ltp
            source = "LIVE_LTP_INIT"

    diff_pts = round(last_fut_ltp - live_vwap, 2) if (finite(last_fut_ltp) and finite(live_vwap)) else np.nan
    return {
        "fut_vwap": round(float(live_vwap), 2) if finite(live_vwap) else np.nan,
        "fut_ltp": round(float(last_fut_ltp), 2) if finite(last_fut_ltp) else np.nan,
        "diff_from_vwap": diff_pts,
        "source": source,
    }


def detect_all_candlestick_markers(df: pd.DataFrame) -> list[dict]:
    """
    Scans every candle in `df` and returns TradingView Lightweight Charts markers
    for 10 high-conviction bullish & bearish candlestick confirmation patterns:
    - Bullish: BULL ENGULF, HAMMER, MORNING STAR, PIERCING, IB BULL
    - Bearish: BEAR ENGULF, SHOOT STAR, EVENING STAR, DARK CLOUD, IB BEAR
    """
    if df is None or len(df) < 3:
        return []

    x = df.reset_index(drop=True).copy()
    ts = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
    unix_ist = (ts.astype("int64") // 10**9) + 19800

    op = pd.to_numeric(x["open"], errors="coerce").to_numpy(dtype=float)
    hi = pd.to_numeric(x["high"], errors="coerce").to_numpy(dtype=float)
    lo = pd.to_numeric(x["low"], errors="coerce").to_numpy(dtype=float)
    cl = pd.to_numeric(x["close"], errors="coerce").to_numpy(dtype=float)

    markers: list[dict] = []
    for i in range(2, len(x)):
        if not all(np.isfinite([op[i], hi[i], lo[i], cl[i], op[i-1], hi[i-1], lo[i-1], cl[i-1], op[i-2], cl[i-2]])):
            continue

        o0, h0, l0, c0 = op[i], hi[i], lo[i], cl[i]
        o1, h1, l1, c1 = op[i - 1], hi[i - 1], lo[i - 1], cl[i - 1]
        o2, h2, l2, c2 = op[i - 2], hi[i - 2], lo[i - 2], cl[i - 2]

        b0 = abs(c0 - o0)
        b1 = abs(c1 - o1)
        b2 = abs(c2 - o2)
        uw0 = h0 - max(o0, c0)
        lw0 = min(o0, c0) - l0
        rng0 = max(h0 - l0, 0.01)

        bull_tag = None
        bear_tag = None

        # 1. Bullish / Bearish Engulfing
        if c1 < o1 and c0 > o0 and o0 <= c1 and c0 >= o1 and b0 > b1 * 1.05:
            bull_tag = "BULL ENGULF"
        elif c1 > o1 and c0 < o0 and o0 >= c1 and c0 <= o1 and b0 > b1 * 1.05:
            bear_tag = "BEAR ENGULF"

        # 2. Morning Star / Evening Star (3-candle institutional reversal)
        if bull_tag is None and c2 < o2 and b2 > rng0 * 0.4 and b1 < b2 * 0.45 and c0 > o0 and c0 > (o2 + c2) / 2.0:
            bull_tag = "MORNING STAR"
        elif bear_tag is None and c2 > o2 and b2 > rng0 * 0.4 and b1 < b2 * 0.45 and c0 < o0 and c0 < (o2 + c2) / 2.0:
            bear_tag = "EVENING STAR"

        # 3. Hammer / Shooting Star
        if bull_tag is None and b0 > 0 and lw0 >= 2.0 * b0 and uw0 <= 0.35 * b0 and (c0 - l0) / rng0 >= 0.65:
            bull_tag = "HAMMER"
        elif bear_tag is None and b0 > 0 and uw0 >= 2.0 * b0 and lw0 <= 0.35 * b0 and (h0 - c0) / rng0 >= 0.65:
            bear_tag = "SHOOT STAR"

        # 4. Piercing Line / Dark Cloud Cover
        if bull_tag is None and c1 < o1 and c0 > o0 and o0 < l1 and c0 > (o1 + c1) / 2.0 and c0 < o1:
            bull_tag = "PIERCING"
        elif bear_tag is None and c1 > o1 and c0 < o0 and o0 > h1 and c0 < (o1 + c1) / 2.0 and c0 > o1:
            bear_tag = "DARK CLOUD"

        # 5. Inside Bar Breakout
        if bull_tag is None and bear_tag is None and h1 <= h2 and l1 >= l2:
            if c0 > h1:
                bull_tag = "IB BULL"
            elif c0 < l1:
                bear_tag = "IB BEAR"

        t_val = int(unix_ist.iloc[i])
        if bull_tag:
            markers.append({
                "time": t_val,
                "position": "belowBar",
                "color": "#089981",
                "shape": "arrowUp",
                "text": bull_tag,
            })
        elif bear_tag:
            markers.append({
                "time": t_val,
                "position": "aboveBar",
                "color": "#f23645",
                "shape": "arrowDown",
                "text": bear_tag,
            })

    return markers


def merge_live_tick_into_candles(
    df: pd.DataFrame,
    live_ltp: Optional[float],
    interval_minutes: int = 5,
    now_utc: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Updates the currently forming live candle tick-by-tick using the latest WebSocket / quote LTP.
    If the live tick belongs to the current active interval bucket, updates its high, low, and close;
    if a new interval bucket has begun, appends a new live candle so the chart ticks smoothly in real time.
    """
    if df is None or df.empty or live_ltp is None or not finite(live_ltp) or float(live_ltp) <= 0:
        return df

    px = float(live_ltp)
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
    x = x.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if x.empty:
        return x

    ref_utc = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    # Only merge live tick during NSE market hours (09:15 - 15:30 IST)
    ref_ist = ref_utc.tz_convert(IST)
    if ref_ist.weekday() >= 5 or not (dt_time(9, 15) <= ref_ist.time() <= dt_time(15, 30)):
        return x

    bucket_start = ref_utc.floor(f"{int(interval_minutes)}min")
    last_ts = x.iloc[-1]["timestamp"]

    if last_ts == bucket_start:
        idx = len(x) - 1
        x.at[idx, "high"] = max(float(x.at[idx, "high"]), px)
        x.at[idx, "low"] = min(float(x.at[idx, "low"]), px)
        x.at[idx, "close"] = px
    elif bucket_start > last_ts:
        new_row = {col: x.iloc[-1][col] for col in x.columns}
        new_row["timestamp"] = bucket_start
        new_row["open"] = px
        new_row["high"] = px
        new_row["low"] = px
        new_row["close"] = px
        if "volume" in new_row:
            new_row["volume"] = 0.0
        x = pd.concat([x, pd.DataFrame([new_row])], ignore_index=True)

    return x
