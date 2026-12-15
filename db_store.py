"""
db_store.py — Persistent SQLite (WAL Mode) Storage, Automatic Integrity Recovery,
Paper Trade Ledger with Trailing SL, Multi-Week Validation Scorecard, and Backup/Restore.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import sqlite3
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
_DB_LOCK = threading.Lock()

PAPER_COLUMNS = [
    "trade_id", "entry_time_ist", "exit_time_ist", "expiry", "instrument_key",
    "option_type", "strike", "lot_size", "quantity", "entry_price",
    "stop_price", "target_price", "exit_price", "status", "gross_pnl",
    "estimated_charges", "slippage_cost", "net_pnl", "exit_reason", "notes",
]


def finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


class PersistentStore:
    """Crash-safe SQLite WAL database with automatic corruption quarantine & CSV/ZIP recovery."""

    def __init__(self, db_path: Path | str = Path("data/nifty_v90.db")):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.recovery_notice = ""
        self._init_and_verify()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_and_verify(self):
        with _DB_LOCK:
            if self.db_path.exists():
                try:
                    conn = self._connect()
                    res = conn.execute("PRAGMA integrity_check;").fetchone()
                    conn.close()
                    if not res or str(res[0]).lower() != "ok":
                        raise sqlite3.DatabaseError(f"Integrity check failed: {res}")
                except Exception as exc:
                    ts = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
                    quarantine = self.db_path.with_name(f"{self.db_path.stem}_corrupt_{ts}.db")
                    shutil.move(str(self.db_path), str(quarantine))
                    self.recovery_notice = f"Corrupted DB quarantined to {quarantine.name}; fresh DB initialized ({exc})."

            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS quote_snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        capture_ts_utc TEXT NOT NULL,
                        provider_ts_utc TEXT NOT NULL,
                        instrument_key TEXT NOT NULL,
                        last_price REAL,
                        bid_price REAL,
                        ask_price REAL,
                        bid_qty INTEGER,
                        ask_qty INTEGER,
                        spread_pct REAL,
                        oi REAL,
                        delta REAL,
                        iv REAL,
                        source TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_qs_key_ts ON quote_snapshots(instrument_key, capture_ts_utc);

                    CREATE TABLE IF NOT EXISTS paper_trades (
                        trade_id TEXT PRIMARY KEY,
                        entry_time_ist TEXT NOT NULL,
                        exit_time_ist TEXT,
                        expiry TEXT,
                        instrument_key TEXT,
                        option_type TEXT,
                        strike REAL,
                        lot_size INTEGER,
                        quantity INTEGER,
                        entry_price REAL,
                        stop_price REAL,
                        target_price REAL,
                        exit_price REAL,
                        status TEXT NOT NULL,
                        gross_pnl REAL,
                        estimated_charges REAL,
                        slippage_cost REAL,
                        net_pnl REAL,
                        exit_reason TEXT,
                        notes TEXT
                    );

                    CREATE TABLE IF NOT EXISTS paper_session_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_date TEXT NOT NULL,
                        market_session_verified INTEGER NOT NULL,
                        data_quality_pass INTEGER NOT NULL,
                        signals_count INTEGER DEFAULT 0,
                        paper_trades_count INTEGER DEFAULT 0,
                        rejected_count INTEGER DEFAULT 0,
                        notes TEXT,
                        recorded_at_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS signal_audit_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        recorded_at_ist TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        quality TEXT,
                        score INTEGER,
                        spot REAL,
                        pcr REAL,
                        oi_vote TEXT,
                        reasons_json TEXT
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def health_check(self) -> dict:
        with _DB_LOCK:
            conn = self._connect()
            try:
                integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
                q_cnt = conn.execute("SELECT COUNT(*) FROM quote_snapshots;").fetchone()[0]
                t_cnt = conn.execute("SELECT COUNT(*) FROM paper_trades;").fetchone()[0]
                s_cnt = conn.execute("SELECT COUNT(*) FROM paper_session_logs;").fetchone()[0]
                a_cnt = conn.execute("SELECT COUNT(*) FROM signal_audit_log;").fetchone()[0]
                return {
                    "db_path": str(self.db_path),
                    "integrity": integrity,
                    "quote_snapshots": int(q_cnt),
                    "paper_trades": int(t_cnt),
                    "session_logs": int(s_cnt),
                    "signal_audits": int(a_cnt),
                    "recovery_notice": self.recovery_notice,
                }
            finally:
                conn.close()

    # -------------------- Quote Snapshots --------------------
    def insert_quote_snapshot(self, row: dict):
        with _DB_LOCK:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO quote_snapshots (
                        capture_ts_utc, provider_ts_utc, instrument_key, last_price,
                        bid_price, ask_price, bid_qty, ask_qty, spread_pct, oi, delta, iv, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(row.get("capture_ts_utc", "")),
                        str(row.get("provider_ts_utc", "")),
                        str(row.get("instrument_key", "")),
                        row.get("last_price"),
                        row.get("bid_price"),
                        row.get("ask_price"),
                        row.get("bid_qty"),
                        row.get("ask_qty"),
                        row.get("spread_pct"),
                        row.get("oi"),
                        row.get("delta"),
                        row.get("iv"),
                        str(row.get("source", "UPSTOX_API")),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def load_quote_snapshots(self, limit: int = 50000) -> pd.DataFrame:
        with _DB_LOCK:
            conn = self._connect()
            try:
                return pd.read_sql_query(
                    f"SELECT * FROM quote_snapshots ORDER BY capture_ts_utc ASC LIMIT {int(limit)}",
                    conn,
                )
            finally:
                conn.close()

    # -------------------- Signal Audit --------------------
    def log_signal_evaluation(self, sig: dict, spot: float):
        oi = sig.get("oi") or {}
        with _DB_LOCK:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO signal_audit_log (
                        recorded_at_ist, decision, quality, score, spot, pcr, oi_vote, reasons_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now(IST).isoformat(),
                        str(sig.get("decision", "NO TRADE")),
                        str(sig.get("quality", "")),
                        int(sig.get("score", 0)),
                        float(spot) if finite(spot) else None,
                        float(oi["pcr"]) if finite(oi.get("pcr")) else None,
                        str(oi.get("vote_bias", "")),
                        json.dumps(sig.get("reasons", []), default=str),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def load_signal_audits(self, limit: int = 200) -> pd.DataFrame:
        with _DB_LOCK:
            conn = self._connect()
            try:
                return pd.read_sql_query(
                    f"SELECT * FROM signal_audit_log ORDER BY id DESC LIMIT {int(limit)}",
                    conn,
                )
            finally:
                conn.close()

    # -------------------- Paper Trades & Trailing SL --------------------
    def load_paper_trades(self) -> pd.DataFrame:
        with _DB_LOCK:
            conn = self._connect()
            try:
                df = pd.read_sql_query("SELECT * FROM paper_trades ORDER BY entry_time_ist ASC", conn)
                if df.empty:
                    return pd.DataFrame(columns=PAPER_COLUMNS)
                for c in PAPER_COLUMNS:
                    if c not in df.columns:
                        df[c] = np.nan
                return df[PAPER_COLUMNS]
            finally:
                conn.close()

    def open_paper_trade(
        self,
        expiry: str,
        option_type: str,
        strike: float,
        lot_size: int,
        entry_price: float,
        stop_price: float,
        target_price: float,
        risk_budget: float = 650.0,
        max_trades_per_day: int = 3,
        max_open_positions: int = 1,
        max_daily_loss_inr: float = 1500.0,
        instrument_key: str = "",
        notes: str = "",
    ) -> str:
        ledger = self.load_paper_trades()
        today_str = datetime.now(IST).date().isoformat()
        today_rows = ledger[ledger["entry_time_ist"].astype(str).str.startswith(today_str)]
        open_count = int((ledger["status"] == "OPEN").sum())
        realized = float(pd.to_numeric(today_rows.loc[today_rows["status"] == "CLOSED", "net_pnl"], errors="coerce").fillna(0).sum())

        if len(today_rows) >= int(max_trades_per_day):
            raise ValueError(f"Daily max trades limit ({max_trades_per_day}) reached.")
        if open_count >= int(max_open_positions):
            raise ValueError(f"Already {open_count} OPEN paper trade active.")
        if realized <= -float(max_daily_loss_inr):
            raise ValueError(f"Daily loss limit (₹{max_daily_loss_inr}) reached.")
        if float(stop_price) >= float(entry_price) or float(target_price) <= float(entry_price):
            raise ValueError("Stop must be below Entry and Target must be above Entry.")

        risk_per_lot = (float(entry_price) - float(stop_price)) * int(lot_size)
        lots = int(float(risk_budget) // risk_per_lot) if risk_per_lot > 0 else 0
        if lots < 1:
            raise ValueError(f"1-lot risk ₹{risk_per_lot:.0f} exceeds risk budget ₹{risk_budget:.0f}.")

        qty = lots * int(lot_size)
        tid = "PAPER-" + stable_hash([time.time_ns(), strike, option_type])
        ikey = instrument_key or f"NIFTY_{expiry}_{int(strike)}_{option_type}"

        with _DB_LOCK:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO paper_trades (
                        trade_id, entry_time_ist, expiry, instrument_key, option_type,
                        strike, lot_size, quantity, entry_price, stop_price, target_price,
                        status, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
                    """,
                    (
                        tid,
                        datetime.now(IST).isoformat(),
                        str(expiry),
                        str(ikey),
                        str(option_type),
                        float(strike),
                        int(lot_size),
                        int(qty),
                        float(entry_price),
                        float(stop_price),
                        float(target_price),
                        str(notes),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return tid

    def close_paper_trade(
        self,
        trade_id: str,
        exit_price: float,
        charges: float = 45.0,
        slippage: float = 0.0,
        reason: str = "MANUAL_EXIT",
    ) -> dict:
        with _DB_LOCK:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM paper_trades WHERE trade_id = ? AND status = 'OPEN'",
                    (str(trade_id),),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Open trade not found: {trade_id}")
                entry = float(row["entry_price"])
                qty = int(row["quantity"])
                gross = round((float(exit_price) - entry) * qty, 2)
                net = round(gross - float(charges) - float(slippage), 2)
                exit_ts = datetime.now(IST).isoformat()
                conn.execute(
                    """
                    UPDATE paper_trades
                    SET exit_price = ?, exit_time_ist = ?, gross_pnl = ?,
                        estimated_charges = ?, slippage_cost = ?, net_pnl = ?,
                        status = 'CLOSED', exit_reason = ?
                    WHERE trade_id = ?
                    """,
                    (
                        float(exit_price),
                        exit_ts,
                        gross,
                        float(charges),
                        float(slippage),
                        net,
                        str(reason),
                        str(trade_id),
                    ),
                )
                conn.commit()
                return {"trade_id": trade_id, "exit_price": float(exit_price), "gross_pnl": gross, "net_pnl": net, "reason": reason}
            finally:
                conn.close()

    def update_stop_price(self, trade_id: str, new_stop: float):
        with _DB_LOCK:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE paper_trades SET stop_price = ? WHERE trade_id = ? AND status = 'OPEN'",
                    (float(new_stop), str(trade_id)),
                )
                conn.commit()
            finally:
                conn.close()

    def sync_open_trades_with_quotes(
        self,
        live_quotes: dict[str, dict],
        chain: Optional[pd.DataFrame] = None,
        trail_trigger_pct: float = 15.0,
        trail_step_pct: float = 10.0,
        charges_fn: Optional[Any] = None,
    ) -> dict:
        """Evaluates OPEN paper trades against WebSocket V3 ticks or Option Chain Bid prices."""
        ledger = self.load_paper_trades()
        open_df = ledger[ledger["status"] == "OPEN"]
        if open_df.empty:
            return {"open_positions": [], "events": []}

        open_positions = []
        events = []
        for _, tr in open_df.iterrows():
            tid = str(tr["trade_id"])
            ikey = str(tr["instrument_key"])
            bid = 0.0

            if ikey in live_quotes:
                q = live_quotes[ikey]
                bid = float(q.get("bid_price") or 0.0) or float(q.get("ltp") or 0.0)

            if bid <= 0.0 and chain is not None and not chain.empty:
                m = chain[(chain["strike"] == float(tr["strike"])) & (chain["option_type"] == str(tr["option_type"]))]
                if not m.empty:
                    r = m.iloc[0]
                    bid = float(r["bid_price"]) if finite(r.get("bid_price")) and float(r["bid_price"]) > 0 else float(r["ltp"])

            if bid <= 0.0:
                continue

            entry = float(tr["entry_price"])
            stop = float(tr["stop_price"])
            target = float(tr["target_price"])
            qty = int(tr["quantity"])
            pnl = round((bid - entry) * qty, 2)
            prof_pct = ((bid - entry) / entry) * 100.0

            trailed = False
            if prof_pct >= trail_trigger_pct:
                cand_sl = round(bid * (1.0 - trail_step_pct / 100.0), 2)
                if cand_sl > stop:
                    self.update_stop_price(tid, cand_sl)
                    stop = cand_sl
                    trailed = True
                    events.append(f"Trailing SL updated for {tid} -> ₹{cand_sl:.2f}")

            if bid <= stop or bid >= target:
                reason = "AUTO_PAPER_SL" if bid <= stop else "AUTO_PAPER_TARGET"
                ch = float(charges_fn(ikey, qty, entry, bid)) if charges_fn else 45.0
                closed = self.close_paper_trade(tid, bid, charges=ch, reason=reason)
                events.append(f"{reason}: {tid} closed @ ₹{bid:.2f} | Net P&L: ₹{closed['net_pnl']:+,.2f}")
            else:
                open_positions.append({
                    "trade_id": tid,
                    "contract": f"{int(tr['strike'])} {tr['option_type']}",
                    "entry": entry,
                    "live_bid": bid,
                    "stop": stop,
                    "target": target,
                    "live_pnl": pnl,
                    "trailed": trailed,
                })
        return {"open_positions": open_positions, "events": events}

    # -------------------- Session Logs & Multi-Week Scorecard --------------------
    def save_session_log(
        self,
        session_date: str,
        market_session_verified: bool,
        data_quality_pass: bool,
        signals_count: int = 0,
        paper_trades_count: int = 0,
        rejected_count: int = 0,
        notes: str = "",
    ):
        with _DB_LOCK:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO paper_session_logs (
                        session_date, market_session_verified, data_quality_pass,
                        signals_count, paper_trades_count, rejected_count, notes, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(session_date),
                        1 if market_session_verified else 0,
                        1 if data_quality_pass else 0,
                        int(signals_count),
                        int(paper_trades_count),
                        int(rejected_count),
                        str(notes),
                        pd.Timestamp.now(tz="UTC").isoformat(),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def load_session_logs(self) -> pd.DataFrame:
        with _DB_LOCK:
            conn = self._connect()
            try:
                return pd.read_sql_query("SELECT * FROM paper_session_logs ORDER BY session_date ASC, id ASC", conn)
            finally:
                conn.close()

    def validation_scorecard(self) -> dict:
        logs = self.load_session_logs()
        trades = self.load_paper_trades()
        closed = trades[trades["status"] == "CLOSED"].copy()
        clean_sessions = 0
        span_days = 0
        if not logs.empty:
            clean_sessions = int(((logs["market_session_verified"] == 1) & (logs["data_quality_pass"] == 1)).sum())
            dts = pd.to_datetime(logs["session_date"], errors="coerce").dropna()
            if len(dts) >= 1:
                span_days = int((dts.max() - dts.min()).days) + 1

        total_closed = len(closed)
        win_rate = 0.0
        profit_factor = 0.0
        net_pnl = 0.0
        if total_closed > 0:
            pnls = pd.to_numeric(closed["net_pnl"], errors="coerce").fillna(0.0)
            net_pnl = float(pnls.sum())
            win_rate = float((pnls > 0).mean() * 100.0)
            gains = float(pnls[pnls > 0].sum())
            losses = float(abs(pnls[pnls < 0].sum()))
            profit_factor = round(gains / losses, 2) if losses > 0 else (99.0 if gains > 0 else 0.0)

        ready = (clean_sessions >= 30) and (total_closed >= 30) and (profit_factor >= 1.35)
        return {
            "clean_sessions": clean_sessions,
            "target_sessions": 30,
            "calendar_span_days": span_days,
            "closed_paper_trades": total_closed,
            "target_trades": 30,
            "win_rate_pct": round(win_rate, 1),
            "profit_factor": profit_factor,
            "net_paper_pnl": round(net_pnl, 2),
            "live_readiness": "VALIDATED_READY" if ready else "IN_PAPER_VALIDATION",
        }

    # -------------------- Full Backup & Recovery --------------------
    def export_full_backup_zip(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("paper_trades.csv", self.load_paper_trades().to_csv(index=False))
            zf.writestr("quote_snapshots.csv", self.load_quote_snapshots(limit=250000).to_csv(index=False))
            zf.writestr("paper_session_logs.csv", self.load_session_logs().to_csv(index=False))
            zf.writestr("signal_audit_log.csv", self.load_signal_audits(limit=50000).to_csv(index=False))
            zf.writestr("health.json", json.dumps(self.health_check(), indent=2))
        return buf.getvalue()

    def restore_paper_trades_csv(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        x = df.copy()
        for col in PAPER_COLUMNS:
            if col not in x.columns:
                x[col] = np.nan
        x = x.dropna(subset=["trade_id", "entry_time_ist", "status"])
        inserted = 0
        with _DB_LOCK:
            conn = self._connect()
            try:
                for _, r in x.iterrows():
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO paper_trades (
                            trade_id, entry_time_ist, exit_time_ist, expiry, instrument_key,
                            option_type, strike, lot_size, quantity, entry_price,
                            stop_price, target_price, exit_price, status, gross_pnl,
                            estimated_charges, slippage_cost, net_pnl, exit_reason, notes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        tuple(None if pd.isna(r[c]) else (r[c].item() if hasattr(r[c], "item") else r[c]) for c in PAPER_COLUMNS),
                    )
                    inserted += 1
                conn.commit()
            finally:
                conn.close()
        return inserted
