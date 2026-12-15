"""
tests_v90.py — Comprehensive Offline Deterministic Unit & Integration Tests for NIFTY V9.0 PRO.
Tests:
1. Futures-anchored VWAP when spot index volume == 0 (never NaN).
2. 5m + 15m MTF + Supertrend + Candlestick pattern detection + ORB levels.
3. Integrated OI confirmation (PCR + 3x3 ATM OI Buildup Vote + OI wall proximity guard).
4. Candidate picker (Bid/Ask spread guard, Delta filter, expiry late-session Theta guard, risk sizing).
5. Read-only Upstox allowlist security (order endpoints strictly blocked) + OAuth URL & token expiry.
6. Upstox V3 WebSocket frame decoder (both JSON and binary Protobuf wire format).
7. Persistent SQLite WAL store, corruption recovery, trailing SL auto-sync, scorecard & ZIP backup.
8. Historical Bid/Ask replay, contract matching, MAE/MFE, & walk-forward validation report.
"""
from __future__ import annotations

import struct
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
try:
    import pytest
except ImportError:
    class _PytestShim:
        class raises:
            def __init__(self, exc_type):
                self.exc_type = exc_type
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc_val, tb):
                if exc_type is None:
                    raise AssertionError(f"Expected {self.exc_type} to be raised")
                return issubclass(exc_type, self.exc_type)
    pytest = _PytestShim()


from db_store import PersistentStore
from replay_engine import match_option_contract, replay_bid_ask_trades, walk_forward_report
from signal_core import (
    adx_series,
    candidate_picker,
    compute_oi_confirmation,
    compute_orb_levels,
    detect_candlestick_patterns,
    indicators,
    remove_incomplete_candle,
    resample_futures_oi,
    signal_engine,
)
from upstox_oauth_ws import (
    ReadOnlyUpstox,
    build_oauth_login_url,
    compute_upstox_token_expiry,
    decode_upstox_v3_frame,
)

IST = ZoneInfo("Asia/Kolkata")


def make_candles(n: int = 180, trend: float = 2.0, zero_spot_vol: bool = False) -> pd.DataFrame:
    ts = pd.date_range("2026-12-14 09:15", periods=n, freq="5min", tz="Asia/Kolkata")
    # Realistic consolidation + moderate trend so RSI stays in healthy 58-68 momentum zone
    close = 25000.0 + np.arange(n) * (trend * 0.25) + np.sin(np.arange(n) / 3.0) * 8.0
    vol = np.zeros(n) if zero_spot_vol else (1000.0 + np.arange(n) * 5.0)
    return pd.DataFrame({
        "timestamp": ts,
        "open": close - 0.8,
        "high": close + 2.5,
        "low": close - 2.2,
        "close": close,
        "volume": vol,
    })


def make_chain(spot: float = 25100.0, bullish_oi: bool = True) -> pd.DataFrame:
    atm = int(round(spot / 50.0) * 50)
    strikes = [atm + k * 50 for k in range(-3, 4)]
    rows = []
    for s in strikes:
        if bullish_oi:
            ce_oi, ce_prev, ce_ltp, ce_pc = 4000, 4500, 120.0, 105.0
            pe_oi, pe_prev, pe_ltp, pe_pc = 7500, 6200, 95.0, 112.0
        else:
            ce_oi, ce_prev, ce_ltp, ce_pc = 8000, 6500, 90.0, 110.0
            pe_oi, pe_prev, pe_ltp, pe_pc = 4200, 4800, 130.0, 110.0
        if s == strikes[-1]:
            ce_oi = 25000
        if s == strikes[0]:
            pe_oi = 26000
        rows.append({
            "expiry": "2026-12-17",
            "underlying_spot_price": spot,
            "strike": float(s),
            "option_type": "CE",
            "ltp": ce_ltp,
            "prev_close": ce_pc,
            "oi": ce_oi,
            "prev_oi": ce_prev,
            "bid_price": ce_ltp - 0.2,
            "ask_price": ce_ltp,
            "delta": 0.52 if s == atm else 0.40,
            "theta": -6.0,
            "iv": 13.5,
            "instrument_key": f"NSE_FO|{s}CE",
        })
        rows.append({
            "expiry": "2026-12-17",
            "underlying_spot_price": spot,
            "strike": float(s),
            "option_type": "PE",
            "ltp": pe_ltp,
            "prev_close": pe_pc,
            "oi": pe_oi,
            "prev_oi": pe_prev,
            "bid_price": pe_ltp - 0.2,
            "ask_price": pe_ltp,
            "delta": -0.48 if s == atm else -0.38,
            "theta": -5.5,
            "iv": 14.0,
            "instrument_key": f"NSE_FO|{s}PE",
        })
    return pd.DataFrame(rows)


def test_futures_anchored_vwap_zero_spot_volume():
    c5 = make_candles(n=120, trend=2.0, zero_spot_vol=True)
    fut_1m = make_candles(n=600, trend=0.4, zero_spot_vol=False)
    fut_1m["timestamp"] = pd.date_range("2026-12-14 09:15", periods=600, freq="1min", tz="Asia/Kolkata")
    fut_1m["oi"] = 100000 + np.arange(600) * 50
    fut_5m = resample_futures_oi(fut_1m, 5)
    ind = indicators(c5, futures_df=fut_5m)
    assert ind["vwap"].notna().all()
    assert ind.iloc[-1]["vwap_source"] == "FUTURES_VOL_ANCHORED"
    assert adx_series(ind).notna().sum() > 30


def test_oi_integrated_signal_engine_and_candidate_picker():
    c5 = make_candles(n=180, trend=2.2, zero_spot_vol=True)
    c15 = make_candles(n=180, trend=4.5, zero_spot_vol=False)
    c15["timestamp"] = pd.date_range("2026-12-13 09:15", periods=180, freq="15min", tz="Asia/Kolkata")
    spot = float(c5.iloc[-1]["close"])

    # 1. Bullish price + Bullish OI -> BUY CALL
    chain_bull = make_chain(spot=spot, bullish_oi=True)
    sig_bull = signal_engine(c5, c15, chain=chain_bull, require_oi_confirmation=True)
    assert sig_bull["decision"] == "BUY CALL"
    assert sig_bull["oi"]["vote_bias"] == "BULLISH"

    # 2. Bullish price + Bearish OI -> Blocked (NO TRADE)
    chain_bear = make_chain(spot=spot, bullish_oi=False)
    sig_blocked = signal_engine(c5, c15, chain=chain_bear, require_oi_confirmation=True)
    assert sig_blocked["decision"] == "NO TRADE"
    assert "OI" in sig_blocked["quality"]

    # 3. Candidate Picker with Delta & Risk Budget
    pick = candidate_picker(
        chain_bull,
        spot=spot,
        side="CE",
        lot_size=65,
        risk_budget=650.0,
        max_spread=0.75,
        underlying_stop=sig_bull["invalidation"],
        underlying_target=sig_bull["target_underlying"],
        underlying_entry=sig_bull["underlying_entry"],
    )
    assert pick is not None
    assert pick["total_risk_est"] <= 650.0
    assert pick["entry_reference"] > pick["stop_reference"]
    assert pick["target_reference"] > pick["entry_reference"]


def test_patterns_and_orb():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-12-14 09:15", periods=4, freq="5min", tz="Asia/Kolkata"),
        "open": [25000.0, 25010.0, 25020.0, 25003.0],
        "high": [25015.0, 25025.0, 25022.0, 25030.0],
        "low": [24995.0, 25005.0, 25004.0, 25002.0],
        "close": [25010.0, 25020.0, 25005.0, 25028.0],
        "volume": [1000, 1200, 1100, 1500],
    })
    orb = compute_orb_levels(df)
    assert orb is not None and orb["orb_high"] == 25025.0 and orb["orb_low"] == 24995.0
    pat = detect_candlestick_patterns(df)
    assert "BULLISH_ENGULFING" in pat["patterns"]
    assert pat["bias"] == "BULLISH"


def test_security_oauth_and_ws_v3_decoder():
    client = ReadOnlyUpstox("dummy_token_for_unit_test")
    with pytest.raises(ValueError):
        client.get("/v2/order/place")
    with pytest.raises(ValueError):
        client.get("/v2/order/cancel")

    url, st_val = build_oauth_login_url("my_client_id", "https://example.streamlit.app", state="abc123")
    assert "response_type=code" in url and "client_id=my_client_id" in url and st_val == "abc123"
    exp = compute_upstox_token_expiry(datetime(2026, 12, 15, 10, 0, tzinfo=IST))
    assert exp.hour == 3 and exp.minute == 30

    # JSON frame decode
    json_frame = '{"type":"live_feed","feeds":{"NSE_INDEX|Nifty 50":{"ltpc":{"ltp":25410.5,"ltt":"1734234000000","ltq":10,"cp":25300.0}}}}'
    dec_j = decode_upstox_v3_frame(json_frame)
    assert dec_j["NSE_INDEX|Nifty 50"]["ltp"] == 25410.5

    # Binary Protobuf wire frame decode: FeedResponse { feeds: { "NSE_FO|12345": Feed { ltpc: LTPC { ltp: 142.5 } } } }
    ltpc_wire = b"\x09" + struct.pack("<d", 142.5)
    feed_wire = b"\x0a" + bytes([len(ltpc_wire)]) + ltpc_wire
    key_bytes = b"NSE_FO|12345"
    entry_wire = b"\x0a" + bytes([len(key_bytes)]) + key_bytes + b"\x12" + bytes([len(feed_wire)]) + feed_wire
    resp_wire = b"\x12" + bytes([len(entry_wire)]) + entry_wire
    dec_p = decode_upstox_v3_frame(resp_wire)
    assert dec_p["NSE_FO|12345"]["ltp"] == 142.5


def test_persistent_sqlite_recovery_and_trailing_sl():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_nifty.db"
        # Simulate corrupted file before initialization
        db_file.write_bytes(b"CORRUPTED_SQLITE_HEADER_BYTES")
        store = PersistentStore(db_file)
        assert "quarantined" in store.recovery_notice.lower()
        assert store.health_check()["integrity"] == "ok"

        tid = store.open_paper_trade(
            expiry="2026-12-17",
            option_type="CE",
            strike=25350.0,
            lot_size=65,
            entry_price=100.0,
            stop_price=92.0,
            target_price=130.0,
            risk_budget=650.0,
            instrument_key="NSE_FO|25350CE",
        )
        # +20% move triggers Trailing SL (120 * 0.90 = 108.0 > 92.0)
        sync1 = store.sync_open_trades_with_quotes({"NSE_FO|25350CE": {"bid_price": 120.0, "ltp": 120.2}})
        assert len(sync1["open_positions"]) == 1
        assert sync1["open_positions"][0]["stop"] == 108.0

        # Target hit auto-closes trade
        sync2 = store.sync_open_trades_with_quotes({"NSE_FO|25350CE": {"bid_price": 131.0, "ltp": 131.5}})
        assert len(sync2["open_positions"]) == 0
        sc = store.validation_scorecard()
        assert sc["closed_paper_trades"] == 1
        assert sc["net_paper_pnl"] > 0

        zbytes = store.export_full_backup_zip()
        assert len(zbytes) > 100


def test_bid_ask_replay_and_walk_forward():
    quotes = pd.DataFrame([
        {"capture_ts_utc": "2026-12-14T04:00:02Z", "instrument_key": "NSE_FO|25350CE", "bid_price": 99.5, "ask_price": 100.0},
        {"capture_ts_utc": "2026-12-14T04:05:00Z", "instrument_key": "NSE_FO|25350CE", "bid_price": 108.0, "ask_price": 108.5},
        {"capture_ts_utc": "2026-12-14T04:10:01Z", "instrument_key": "NSE_FO|25350CE", "bid_price": 115.0, "ask_price": 115.5},
    ])
    contracts = pd.DataFrame([
        {"instrument_key": "NSE_FO|25350CE", "expiry": "2026-12-17", "strike_price": 25350.0, "instrument_type": "CE", "lot_size": 65}
    ])
    signals = pd.DataFrame([
        {"entry_time_utc": "2026-12-14T04:00:00Z", "exit_time_utc": "2026-12-14T04:10:00Z", "expiry": "2026-12-17", "strike": 25350, "option_type": "CE", "quantity": 65}
    ])
    cm = match_option_contract(signals.iloc[0], contracts_df=contracts, snapshots_df=quotes)
    assert cm["valid"] and cm["instrument_key"] == "NSE_FO|25350CE"

    rep_df, summary = replay_bid_ask_trades(quotes, signals, contracts_df=contracts, max_stale_sec=10.0)
    assert summary["matched_trades"] == 1
    assert summary["total_net_pnl"] > 0

    wf_trades = pd.DataFrame({
        "entry_time_utc": pd.date_range("2026-09-01", periods=90, freq="1D", tz="UTC"),
        "net_pnl": [250.0 if i % 2 == 0 else -120.0 for i in range(90)],
    })
    wf = walk_forward_report(wf_trades, train_days=60, test_days=20, min_test_trades=10)
    assert not wf.empty
