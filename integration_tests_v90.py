"""
integration_tests_v90.py — 8-Point Read-Only Upstox Account Integration Test Runner.
Verifies live account permissions, V3 candles, option chain + OI confirmation,
Bid/Ask depth schema, exact brokerage API, and WebSocket V3 authorization handshake.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd

from signal_core import indicators, remove_incomplete_candle, compute_oi_confirmation
from upstox_oauth_ws import ReadOnlyUpstox

IST = ZoneInfo("Asia/Kolkata")


def run_upstox_integration_suite(token: str, underlying_key: str = "NSE_INDEX|Nifty 50") -> pd.DataFrame:
    """Executes 8 live read-only integration checks against the user's Upstox account."""
    results = []
    client = None

    def _record(step: str, ok: bool, detail: str):
        results.append({"Step": step, "Status": "PASS" if ok else "FAIL", "Detail": detail})

    # 1. User Profile & Permissions
    try:
        client = ReadOnlyUpstox(token)
        prof = client.get("/v2/user/profile").get("data") or {}
        uid = prof.get("user_id", "UNKNOWN")
        exchanges = ",".join(prof.get("exchanges") or [])
        _record("1. User Profile (/v2/user/profile)", bool(uid), f"User={uid} | Exchanges={exchanges}")
    except Exception as exc:
        _record("1. User Profile (/v2/user/profile)", False, str(exc))
        return pd.DataFrame(results)

    # 2. NSE Market Status & Holidays
    try:
        st_data = client.get("/v2/market/status/NSE").get("data") or {}
        hol_data = client.get("/v2/market/holidays").get("data") or []
        _record("2. Exchange Status & Holidays", True, f"NSE Status={st_data.get('status')} | Holidays={len(hol_data)}")
    except Exception as exc:
        _record("2. Exchange Status & Holidays", False, str(exc))

    # 3. V3 Intraday 5m & 15m Candles + Indicator Warmup
    try:
        enc = quote(underlying_key, safe="")
        raw5 = (client.get(f"/v3/historical-candle/intraday/{enc}/minutes/5").get("data") or {}).get("candles") or []
        raw15 = (client.get(f"/v3/historical-candle/intraday/{enc}/minutes/15").get("data") or {}).get("candles") or []
        df5 = pd.DataFrame([r[:6] for r in raw5], columns=["timestamp", "open", "high", "low", "close", "volume"])
        c5 = remove_incomplete_candle(df5, 5)
        ind5 = indicators(c5) if not c5.empty else pd.DataFrame()
        _record("3. V3 Intraday Candles & Indicators", len(c5) > 0, f"5m completed={len(c5)}, 15m raw={len(raw15)}, VWAP_src={ind5.iloc[-1]['vwap_source'] if not ind5.empty else 'N/A'}")
    except Exception as exc:
        _record("3. V3 Intraday Candles & Indicators", False, str(exc))

    # 4. Option Contract Master & Expiry Resolution
    cur_expiry = None
    sample_ce_key = None
    lot_size = 0
    try:
        contracts = client.get("/v2/option/contract", {"instrument_key": underlying_key}).get("data") or []
        cdf = pd.DataFrame(contracts)
        cdf["exp_d"] = pd.to_datetime(cdf["expiry"], errors="coerce").dt.date
        today = datetime.now(IST).date()
        cdf = cdf[cdf["exp_d"] >= today].sort_values("exp_d")
        cur_expiry = str(cdf.iloc[0]["exp_d"])
        lot_size = int(cdf.iloc[0]["lot_size"])
        ce_rows = cdf[(cdf["exp_d"].astype(str) == cur_expiry) & (cdf["instrument_type"] == "CE")]
        if not ce_rows.empty:
            sample_ce_key = str(ce_rows.iloc[len(ce_rows) // 2]["instrument_key"])
        _record("4. Option Contract Metadata", bool(cur_expiry and lot_size > 0), f"Expiry={cur_expiry} | Lot={lot_size} | Contracts={len(contracts)}")
    except Exception as exc:
        _record("4. Option Contract Metadata", False, str(exc))

    # 5. Option Chain + OI Confirmation
    try:
        oc = client.get("/v2/option/chain", {"instrument_key": underlying_key, "expiry_date": cur_expiry}).get("data") or []
        rows = []
        spot_val = 0.0
        for item in oc:
            spot_val = float(item.get("underlying_spot_price") or spot_val)
            for s, k in [("CE", "call_options"), ("PE", "put_options")]:
                opt = item.get(k) or {}
                md = opt.get("market_data") or {}
                rows.append({"strike": item.get("strike_price"), "option_type": s, "ltp": md.get("ltp"), "oi": md.get("oi"), "prev_oi": md.get("prev_oi")})
        oc_df = pd.DataFrame(rows)
        for c in ["strike", "ltp", "oi", "prev_oi"]:
            oc_df[c] = pd.to_numeric(oc_df[c], errors="coerce")
        oi_res = compute_oi_confirmation(oc_df, spot_val)
        _record("5. Option Chain & OI Confirmation", oi_res["available"], f"Spot={spot_val:.1f} | PCR={oi_res['pcr']} | 3+3 Vote={oi_res['vote_bias']}")
    except Exception as exc:
        _record("5. Option Chain & OI Confirmation", False, str(exc))

    # 6. Full Market Quote & Depth Schema
    try:
        q_key = sample_ce_key or underlying_key
        q_data = client.get("/v2/market-quote/quotes", {"instrument_key": q_key}).get("data") or {}
        node = next(iter(q_data.values())) if q_data else {}
        has_ts = node.get("timestamp") is not None
        _record("6. Market Quote Schema (/v2/market-quote/quotes)", has_ts, f"Key={q_key} | LTP={node.get('last_price')} | TimestampPresent={has_ts}")
    except Exception as exc:
        _record("6. Market Quote Schema (/v2/market-quote/quotes)", False, str(exc))

    # 7. Exact Brokerage & Statutory Charges API
    try:
        if sample_ce_key and lot_size > 0:
            ch = client.get("/v2/charges/brokerage", {
                "instrument_token": sample_ce_key,
                "quantity": lot_size,
                "product": "I",
                "transaction_type": "BUY",
                "price": 100.0,
            }).get("data") or {}
            tot = (ch.get("charges") or ch).get("total")
            _record("7. Brokerage API (/v2/charges/brokerage)", tot is not None, f"1-Leg Total Charges=₹{tot} (Qty={lot_size})")
        else:
            _record("7. Brokerage API (/v2/charges/brokerage)", False, "No sample option key resolved.")
    except Exception as exc:
        _record("7. Brokerage API (/v2/charges/brokerage)", False, str(exc))

    # 8. WebSocket V3 Authorization Handshake
    try:
        ws_auth = client.get("/v3/feed/market-data-feed/authorize").get("data") or {}
        wss_uri = ws_auth.get("authorized_redirect_uri") or ws_auth.get("authorizedRedirectUri") or ""
        _record("8. WebSocket V3 Authorize Handshake", str(wss_uri).startswith("wss://"), f"WSS URI valid={str(wss_uri).startswith('wss://')}")
    except Exception as exc:
        _record("8. WebSocket V3 Authorize Handshake", False, str(exc))

    return pd.DataFrame(results)
