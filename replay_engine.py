"""
replay_engine.py — Historical Option Bid/Ask Snapshot Replay, Contract Matching Validation,
MAE/MFE Excursion Analysis, and Chronological Walk-Forward Validation.
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd


def _safe_int(val, default: int = 0) -> int:
    num = pd.to_numeric(val, errors="coerce")
    return int(num) if pd.notna(num) and np.isfinite(num) else int(default)



def match_option_contract(
    signal_row: pd.Series | dict,
    contracts_df: Optional[pd.DataFrame] = None,
    snapshots_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Resolves and validates an option contract from either exact instrument_key
    or (expiry, strike, option_type) metadata, checking lot_size and quote availability.
    """
    ikey = str(signal_row.get("instrument_key") or "").strip()
    expiry = str(signal_row.get("expiry") or "").strip()
    opt_type = str(signal_row.get("option_type") or "").strip().upper()
    strike = pd.to_numeric(signal_row.get("strike"), errors="coerce")

    matched_key = ikey
    lot_size = _safe_int(signal_row.get("lot_size"), 0)
    match_method = "DIRECT_KEY" if ikey else "UNMATCHED"

    if contracts_df is not None and not contracts_df.empty:
        c = contracts_df.copy()
        if ikey and "instrument_key" in c.columns:
            sub = c[c["instrument_key"].astype(str).str.strip() == ikey]
            if not sub.empty:
                r = sub.iloc[0]
                lot_size = _safe_int(r.get("lot_size"), lot_size)
                expiry = str(r.get("expiry", expiry))
                strike = pd.to_numeric(r.get("strike_price", r.get("strike", strike)), errors="coerce")
                opt_type = str(r.get("instrument_type", r.get("option_type", opt_type))).upper()
                match_method = "CONTRACT_MASTER_EXACT"
        elif expiry and opt_type and np.isfinite(strike):
            s_col = "strike_price" if "strike_price" in c.columns else "strike"
            t_col = "instrument_type" if "instrument_type" in c.columns else "option_type"
            c[s_col] = pd.to_numeric(c[s_col], errors="coerce")
            sub = c[
                (c["expiry"].astype(str).str.startswith(expiry))
                & (c[t_col].astype(str).str.upper() == opt_type)
                & (np.isclose(c[s_col], float(strike), atol=0.01))
            ]
            if not sub.empty:
                r = sub.iloc[0]
                matched_key = str(r.get("instrument_key") or matched_key)
                lot_size = _safe_int(r.get("lot_size"), lot_size)
                match_method = "CONTRACT_MASTER_TUPLE"

    has_quotes = False
    if snapshots_df is not None and not snapshots_df.empty and matched_key:
        has_quotes = bool((snapshots_df["instrument_key"].astype(str).str.strip() == matched_key).any())

    valid = bool(matched_key) and (lot_size > 0 or has_quotes)
    return {
        "valid": valid,
        "instrument_key": matched_key,
        "expiry": expiry,
        "strike": float(strike) if np.isfinite(strike) else None,
        "option_type": opt_type,
        "lot_size": lot_size,
        "has_quote_snapshots": has_quotes,
        "match_method": match_method,
    }


def replay_bid_ask_trades(
    quotes_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    contracts_df: Optional[pd.DataFrame] = None,
    max_stale_sec: float = 15.0,
    max_entry_spread_pct: float = 1.0,
    round_trip_charges_inr: float = 45.0,
    slippage_per_unit_per_side: float = 0.05,
) -> tuple[pd.DataFrame, dict]:
    """
    Replays historical option signals against recorded Bid/Ask quote snapshots.
    - Entry fills at recorded Ask (+ slippage buffer) after enforcing staleness & spread guards.
    - Tracks intra-trade MAE/MFE across intermediate snapshots; respects stop_price / target_price if present.
    - Exit fills at recorded Bid (- slippage buffer) and deducts exact charges.
    """
    req_q = {"capture_ts_utc", "instrument_key", "bid_price", "ask_price"}
    if quotes_df is None or quotes_df.empty or not req_q.issubset(quotes_df.columns):
        raise ValueError(f"Quotes data missing required columns: {sorted(req_q - set(quotes_df.columns if quotes_df is not None else []))}")

    req_s = {"entry_time_utc", "exit_time_utc"}
    if signals_df is None or signals_df.empty or not req_s.issubset(signals_df.columns):
        raise ValueError(f"Signals data missing required columns: {sorted(req_s - set(signals_df.columns if signals_df is not None else []))}")

    q = quotes_df.copy()
    q["capture_ts_utc"] = pd.to_datetime(q["capture_ts_utc"], utc=True, errors="coerce")
    q["bid_price"] = pd.to_numeric(q["bid_price"], errors="coerce")
    q["ask_price"] = pd.to_numeric(q["ask_price"], errors="coerce")
    q = q.dropna(subset=["capture_ts_utc", "instrument_key", "bid_price", "ask_price"])
    q = q[(q["bid_price"] > 0) & (q["ask_price"] >= q["bid_price"])].sort_values("capture_ts_utc").reset_index(drop=True)

    results = []
    rejected = []

    for idx, sig in signals_df.iterrows():
        cm = match_option_contract(sig, contracts_df=contracts_df, snapshots_df=q)
        if not cm["valid"] or not cm["instrument_key"]:
            rejected.append({"row": idx, "reason": f"CONTRACT_UNMATCHED ({cm['match_method']})"})
            continue

        ikey = cm["instrument_key"]
        en_ts = pd.to_datetime(sig["entry_time_utc"], utc=True, errors="coerce")
        ex_ts = pd.to_datetime(sig["exit_time_utc"], utc=True, errors="coerce")
        if pd.isna(en_ts) or pd.isna(ex_ts) or ex_ts <= en_ts:
            rejected.append({"row": idx, "instrument_key": ikey, "reason": "INVALID_ENTRY_EXIT_WINDOW"})
            continue

        qty = _safe_int(sig.get("quantity"), cm["lot_size"] or 0)
        if qty <= 0:
            rejected.append({"row": idx, "instrument_key": ikey, "reason": "INVALID_QUANTITY"})
            continue

        sub = q[q["instrument_key"].astype(str).str.strip() == ikey]
        if sub.empty:
            rejected.append({"row": idx, "instrument_key": ikey, "reason": "NO_QUOTES_FOR_CONTRACT"})
            continue

        qe_df = sub[sub["capture_ts_utc"] >= en_ts].head(1)
        if qe_df.empty:
            rejected.append({"row": idx, "instrument_key": ikey, "reason": "NO_POST_ENTRY_QUOTE"})
            continue

        qe = qe_df.iloc[0]
        entry_lag = (qe["capture_ts_utc"] - en_ts).total_seconds()
        if entry_lag > float(max_stale_sec):
            rejected.append({"row": idx, "instrument_key": ikey, "reason": f"STALE_ENTRY_QUOTE ({entry_lag:.1f}s)"})
            continue

        entry_spread_pct = (qe["ask_price"] - qe["bid_price"]) / ((qe["ask_price"] + qe["bid_price"]) / 2.0) * 100.0
        if entry_spread_pct > float(max_entry_spread_pct):
            rejected.append({"row": idx, "instrument_key": ikey, "reason": f"WIDE_ENTRY_SPREAD ({entry_spread_pct:.2f}%)"})
            continue

        entry_fill = float(qe["ask_price"]) + float(slippage_per_unit_per_side)
        stop_px = pd.to_numeric(sig.get("stop_price"), errors="coerce")
        target_px = pd.to_numeric(sig.get("target_price"), errors="coerce")

        path = sub[(sub["capture_ts_utc"] >= qe["capture_ts_utc"]) & (sub["capture_ts_utc"] <= ex_ts)].copy()
        exit_fill = None
        exit_reason = "SCHEDULED_TIME_EXIT"
        actual_exit_ts = ex_ts
        mae = 0.0
        mfe = 0.0

        for _, bar in path.iterrows():
            bid_now = float(bar["bid_price"])
            unrealized = (bid_now - entry_fill) * qty
            mae = min(mae, unrealized)
            mfe = max(mfe, unrealized)
            if np.isfinite(stop_px) and bid_now <= float(stop_px):
                exit_fill = max(0.05, bid_now - float(slippage_per_unit_per_side))
                exit_reason = "REPLAY_STOP_HIT"
                actual_exit_ts = bar["capture_ts_utc"]
                break
            if np.isfinite(target_px) and bid_now >= float(target_px):
                exit_fill = max(0.05, bid_now - float(slippage_per_unit_per_side))
                exit_reason = "REPLAY_TARGET_HIT"
                actual_exit_ts = bar["capture_ts_utc"]
                break

        if exit_fill is None:
            qx_df = sub[sub["capture_ts_utc"] >= ex_ts].head(1)
            if qx_df.empty and not path.empty:
                qx_df = path.tail(1)
            if qx_df.empty:
                rejected.append({"row": idx, "instrument_key": ikey, "reason": "NO_EXIT_QUOTE"})
                continue
            qx = qx_df.iloc[0]
            exit_fill = max(0.05, float(qx["bid_price"]) - float(slippage_per_unit_per_side))
            actual_exit_ts = qx["capture_ts_utc"]

        gross = round((exit_fill - entry_fill) * qty, 2)
        slip_total = round(2.0 * float(slippage_per_unit_per_side) * qty, 2)
        net = round(gross - float(round_trip_charges_inr), 2)

        results.append({
            "instrument_key": ikey,
            "match_method": cm["match_method"],
            "entry_time_utc": qe["capture_ts_utc"].isoformat(),
            "exit_time_utc": actual_exit_ts.isoformat(),
            "entry_ask_fill": round(entry_fill, 2),
            "exit_bid_fill": round(exit_fill, 2),
            "entry_spread_pct": round(entry_spread_pct, 3),
            "quantity": qty,
            "gross_pnl": gross,
            "charges_inr": round(float(round_trip_charges_inr), 2),
            "slippage_inr": slip_total,
            "net_pnl": net,
            "mae_inr": round(mae, 2),
            "mfe_inr": round(mfe, 2),
            "exit_reason": exit_reason,
        })

    res_df = pd.DataFrame(results)
    if res_df.empty:
        summary = {
            "matched_trades": 0,
            "rejected_signals": len(rejected),
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "total_net_pnl": 0.0,
            "max_drawdown_inr": 0.0,
            "rejections": rejected,
        }
        return res_df, summary

    eq = res_df["net_pnl"].cumsum()
    dd = eq - eq.cummax()
    gains = float(res_df.loc[res_df["net_pnl"] > 0, "net_pnl"].sum())
    losses = float(abs(res_df.loc[res_df["net_pnl"] < 0, "net_pnl"].sum()))
    pf = round(gains / losses, 2) if losses > 0 else (99.0 if gains > 0 else 0.0)

    summary = {
        "matched_trades": int(len(res_df)),
        "rejected_signals": int(len(rejected)),
        "win_rate_pct": round(float((res_df["net_pnl"] > 0).mean() * 100.0), 1),
        "profit_factor": pf,
        "total_net_pnl": round(float(res_df["net_pnl"].sum()), 2),
        "max_drawdown_inr": round(float(dd.min()), 2),
        "rejections": rejected,
    }
    return res_df, summary


def walk_forward_report(trades: pd.DataFrame, train_days: int = 60, test_days: int = 20, min_test_trades: int = 20) -> pd.DataFrame:
    required = {"entry_time_utc", "net_pnl"}
    if trades is None or trades.empty or not required.issubset(trades.columns):
        return pd.DataFrame()
    x = trades.copy()
    x["entry_time_utc"] = pd.to_datetime(x["entry_time_utc"], utc=True, errors="coerce")
    x["net_pnl"] = pd.to_numeric(x["net_pnl"], errors="coerce")
    x = x.dropna(subset=["entry_time_utc", "net_pnl"]).sort_values("entry_time_utc")
    if x.empty:
        return pd.DataFrame()

    cursor = x["entry_time_utc"].min().floor("D") + pd.Timedelta(days=int(train_days))
    end = x["entry_time_utc"].max().ceil("D")
    rows = []
    while cursor + pd.Timedelta(days=int(test_days)) <= end + pd.Timedelta(days=1):
        stop = cursor + pd.Timedelta(days=int(test_days))
        test = x[(x["entry_time_utc"] >= cursor) & (x["entry_time_utc"] < stop)]
        if not test.empty:
            gains = float(test.loc[test["net_pnl"] > 0, "net_pnl"].sum())
            losses = float(abs(test.loc[test["net_pnl"] < 0, "net_pnl"].sum()))
            rows.append({
                "test_start": str(cursor.date()),
                "test_end": str(stop.date()),
                "trades": int(len(test)),
                "net_pnl": round(float(test["net_pnl"].sum()), 2),
                "win_rate": round(float((test["net_pnl"] > 0).mean()), 3),
                "profit_factor": round(gains / losses, 3) if losses > 0 else None,
                "minimum_trade_count_met": bool(len(test) >= int(min_test_trades)),
            })
        cursor = stop
    return pd.DataFrame(rows)
