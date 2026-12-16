"""
app.py — NIFTY V9.1 PRO Personal Options Trading & Research Desk (Streamlit Edition).
Upgrades in V9.1 Live-Stream Edition:
- Automatic real-time updating NIFTY Spot Price + Current Month Future VWAP side-by-side
  in a live @st.fragment header bar (updates every 2–3 seconds automatically like Upstox terminal,
  using Upstox WebSocket V3 stream + instant REST quote fallback, zero manual refresh needed).
- Auto-syncs OPEN paper trades (Trailing SL & Target) on every live tick.
- Gap-free full-width Plotly candlestick charts (hides non-trading overnight & weekend hours).
- Multi-Layer OI confirmation, OAuth 2.0, Bid/Ask Replay, SQLite WAL Persistence, & 8-Point Integration Tests.
"""
from __future__ import annotations

import io
import threading
from datetime import date, datetime, timedelta, time as dt_time
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from db_store import PersistentStore
from integration_tests_v90 import run_upstox_integration_suite
from replay_engine import replay_bid_ask_trades, walk_forward_report
import json as _json_tv
import streamlit.components.v1 as components

from signal_core import (
    candidate_picker,
    compute_oi_confirmation,
    compute_orb_levels,
    detect_candlestick_patterns,
    finite,
    indicators,
    remove_incomplete_candle,
    resample_futures_oi,
    signal_engine,
)

try:
    from signal_core import detect_all_candlestick_markers, merge_live_tick_into_candles
except ImportError:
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

try:
    from tv_live_chart import render_upstox_tv_chart
    HAS_TV_CHART = True
except ImportError:
    def _clean_series(df: pd.DataFrame, col: str, time_col: str = "unix_ist") -> list[dict]:
        if col not in df.columns:
            return []
        sub = df[[time_col, col]].dropna()
        out = []
        for t, v in zip(sub[time_col], sub[col]):
            fv = float(v)
            if np.isfinite(fv):
                out.append({"time": int(t), "value": round(fv, 2)})
        return out


    def render_upstox_tv_chart(
        df: pd.DataFrame,
        timeframe_label: str = "5",
        interval_minutes: int = 5,
        live_spot: Optional[float] = None,
        prev_close: Optional[float] = None,
        markers: Optional[list[dict]] = None,
        prev_day: Optional[dict] = None,
        orb: Optional[dict] = None,
        call_wall: Optional[float] = None,
        put_wall: Optional[float] = None,
        height: int = 470,
    ):
        """Renders TradingView Lightweight Chart with Upstox UI layout, all indicators, and pattern markers."""
        if df is None or df.empty:
            return

        x = df.tail(110).copy().reset_index(drop=True)
        ts = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
        # Shift timestamps by +5:30 IST offset so TradingView Lightweight Charts displays exact IST axis labels
        x["unix_ist"] = (ts.astype("int64") // 10**9) + 19800
        x = x.dropna(subset=["unix_ist", "open", "high", "low", "close"]).drop_duplicates("unix_ist", keep="last")

        candles_json = []
        st_bull_json = []
        st_bear_json = []

        for _, r in x.iterrows():
            t_sec = int(r["unix_ist"])
            o, h, l, c = round(float(r["open"]), 2), round(float(r["high"]), 2), round(float(r["low"]), 2), round(float(r["close"]), 2)
            candles_json.append({"time": t_sec, "open": o, "high": h, "low": l, "close": c})

            if "supertrend" in x.columns and pd.notna(r.get("supertrend")) and np.isfinite(float(r["supertrend"])):
                sv = round(float(r["supertrend"]), 2)
                sdir = int(r.get("st_dir") or 1)
                if sdir == 1:
                    st_bull_json.append({"time": t_sec, "value": sv})
                else:
                    st_bear_json.append({"time": t_sec, "value": sv})

        ema9_json = _clean_series(x, "ema_9")
        ema21_json = _clean_series(x, "ema_21")
        ema50_json = _clean_series(x, "ema_50")
        vwap_json = _clean_series(x, "vwap")
        bb_up_json = _clean_series(x, "bb_upper")
        bb_lo_json = _clean_series(x, "bb_lower")

        # Filter markers to visible time range
        min_t = int(x["unix_ist"].min()) if not x.empty else 0
        vis_markers = [m for m in (markers or []) if int(m.get("time", 0)) >= min_t]

        last_row = x.iloc[-1]
        cur_price = float(live_spot) if (live_spot is not None and np.isfinite(float(live_spot)) and float(live_spot) > 0) else float(last_row["close"])
        ref_pc = float(prev_close) if (prev_close is not None and np.isfinite(float(prev_close)) and float(prev_close) > 0) else float(x.iloc[0]["open"])
        net_chg = round(cur_price - ref_pc, 2)
        pct_chg = round((net_chg / ref_pc) * 100.0, 2) if ref_pc > 0 else 0.0
        sign_str = "+" if net_chg >= 0 else ""
        hdr_color = "#089981" if net_chg >= 0 else "#f23645"

        # Latest indicator readout for top legend
        rsi_val = f"{float(last_row['rsi_14']):.1f}" if ("rsi_14" in last_row and pd.notna(last_row["rsi_14"])) else "N/A"
        adx_val = f"{float(last_row['adx_14']):.1f}" if ("adx_14" in last_row and pd.notna(last_row["adx_14"])) else "N/A"
        vwap_val = f"{float(last_row['vwap']):.1f}" if ("vwap" in last_row and pd.notna(last_row["vwap"])) else "N/A"
        latest_pat = vis_markers[-1]["text"] if vis_markers else "SCANNING"

        price_lines = []
        if prev_day:
            if prev_day.get("pdh"):
                price_lines.append({"price": float(prev_day["pdh"]), "color": "#ff6d00", "style": 2, "title": "PDH"})
            if prev_day.get("pdl"):
                price_lines.append({"price": float(prev_day["pdl"]), "color": "#0288d1", "style": 2, "title": "PDL"})
        if orb:
            if orb.get("orb_high"):
                price_lines.append({"price": float(orb["orb_high"]), "color": "#f57c00", "style": 1, "title": "ORB H"})
            if orb.get("orb_low"):
                price_lines.append({"price": float(orb["orb_low"]), "color": "#2e7d32", "style": 1, "title": "ORB L"})
        if call_wall is not None and np.isfinite(float(call_wall)):
            price_lines.append({"price": float(call_wall), "color": "#d32f2f", "style": 3, "title": "CALL WALL"})
        if put_wall is not None and np.isfinite(float(put_wall)):
            price_lines.append({"price": float(put_wall), "color": "#00796b", "style": 3, "title": "PUT WALL"})

        payload_json = json.dumps({
            "candles": candles_json,
            "ema9": ema9_json,
            "ema21": ema21_json,
            "ema50": ema50_json,
            "vwap": vwap_json,
            "st_bull": st_bull_json,
            "st_bear": st_bear_json,
            "bb_up": bb_up_json,
            "bb_lo": bb_lo_json,
            "markers": vis_markers,
            "price_lines": price_lines,
            "interval_sec": int(interval_minutes) * 60,
        })

        html_code = f"""
        <!DOCTYPE html>
        <html>
        <head>
          <meta charset="utf-8" />
          <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
          <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
            body {{ background: #ffffff; color: #131722; overflow: hidden; }}
            .tv-wrap {{ position: relative; width: 100%; height: {height}px; border: 1px solid #e0e3eb; border-radius: 8px; background: #ffffff; }}
            .tv-toolbar {{
              display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
              padding: 6px 10px; border-bottom: 1px solid #f0f3fa; background: #ffffff; gap: 6px;
            }}
            .tv-title-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
            .tv-sym {{ font-weight: 700; font-size: 14px; color: #131722; }}
            .live-dot {{
              width: 9px; height: 9px; border-radius: 50%; background: #089981;
              box-shadow: 0 0 0 3px rgba(8, 153, 129, 0.22); animation: pulse 1.4s infinite;
            }}
            @keyframes pulse {{ 0% {{ opacity: 1; }} 50% {{ opacity: 0.45; }} 100% {{ opacity: 1; }} }}
            .tv-price {{ font-weight: 700; font-size: 13.5px; color: {hdr_color}; }}
            .tv-ind-strip {{ font-size: 11px; color: #5d606b; padding: 3px 10px; background: #f8f9fd; border-bottom: 1px solid #f0f3fa; display: flex; flex-wrap: wrap; gap: 10px; }}
            .pill-group {{ display: flex; flex-wrap: wrap; gap: 4px; }}
            .pill {{
              border: 1px solid #d1d4dc; background: #f8f9fd; color: #131722;
              font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 4px; cursor: pointer;
            }}
            .pill.active {{ background: #2962ff; color: #ffffff; border-color: #2962ff; }}
            #chart-box {{ width: 100%; height: {height - 66}px; position: relative; }}
            .countdown-badge {{
              position: absolute; right: 6px; bottom: 28px; z-index: 20;
              background: {hdr_color}; color: #fff; font-size: 11px; font-weight: 700;
              padding: 2px 6px; border-radius: 4px; pointer-events: none;
              box-shadow: 0 1px 4px rgba(0,0,0,0.18);
            }}
          </style>
        </head>
        <body>
          <div class="tv-wrap">
            <div class="tv-toolbar">
              <div class="tv-title-row">
                <span class="tv-sym">Nifty 50 · {timeframe_label}m · NSE</span>
                <span class="live-dot"></span>
                <span class="tv-price">{cur_price:,.2f} {sign_str}{net_chg:.2f} ({sign_str}{pct_chg:.2f}%)</span>
              </div>
              <div class="pill-group">
                <button class="pill active" id="btn-ema" onclick="toggleLayer('ema')">EMA 9/21/50</button>
                <button class="pill active" id="btn-vwap" onclick="toggleLayer('vwap')">VWAP</button>
                <button class="pill active" id="btn-st" onclick="toggleLayer('st')">Supertrend</button>
                <button class="pill active" id="btn-bb" onclick="toggleLayer('bb')">BB</button>
                <button class="pill active" id="btn-pat" onclick="toggleLayer('pat')">Patterns</button>
              </div>
            </div>
            <div class="tv-ind-strip">
              <span><b style="color:#2962ff">EMA9</b> / <b style="color:#ff6d00">21</b> / <b style="color:#9c27b0">50</b></span>
              <span><b style="color:#e91e63">VWAP:</b> {vwap_val}</span>
              <span><b>RSI(14):</b> {rsi_val}</span>
              <span><b>ADX(14):</b> {adx_val}</span>
              <span><b style="color:#089981">Last Pattern:</b> {latest_pat}</span>
            </div>
            <div id="chart-box">
              <div class="countdown-badge" id="cd-badge">00:00</div>
            </div>
          </div>

          <script>
            const DATA = {payload_json};
            const box = document.getElementById('chart-box');
            const chart = LightweightCharts.createChart(box, {{
              width: box.clientWidth,
              height: box.clientHeight,
              layout: {{
                background: {{ type: 'solid', color: '#ffffff' }},
                textColor: '#131722',
                fontSize: 11,
              }},
              grid: {{
                vertLines: {{ color: '#f0f3fa' }},
                horzLines: {{ color: '#f0f3fa' }},
              }},
              crosshair: {{
                mode: LightweightCharts.CrosshairMode.Normal,
              }},
              rightPriceScale: {{
                borderColor: '#e0e3eb',
                autoScale: true,
              }},
              timeScale: {{
                borderColor: '#e0e3eb',
                timeVisible: true,
                secondsVisible: false,
                rightOffset: 6,
                barSpacing: 8,
              }},
            }});

            const candleSeries = chart.addCandlestickSeries({{
              upColor: '#089981',
              downColor: '#f23645',
              borderVisible: false,
              wickUpColor: '#089981',
              wickDownColor: '#f23645',
            }});
            candleSeries.setData(DATA.candles);
            candleSeries.setMarkers(DATA.markers);

            // Key Levels (PDH, PDL, ORB, Call/Put OI Walls)
            DATA.price_lines.forEach(pl => {{
              candleSeries.createPriceLine({{
                price: pl.price,
                color: pl.color,
                lineWidth: 1,
                lineStyle: pl.style,
                axisLabelVisible: true,
                title: pl.title,
              }});
            }});

            const ema9 = chart.addLineSeries({{ color: '#2962ff', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
            ema9.setData(DATA.ema9);

            const ema21 = chart.addLineSeries({{ color: '#ff6d00', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
            ema21.setData(DATA.ema21);

            const ema50 = chart.addLineSeries({{ color: '#9c27b0', lineWidth: 1.3, priceLineVisible: false, lastValueVisible: false }});
            ema50.setData(DATA.ema50);

            const vwapLine = chart.addLineSeries({{ color: '#e91e63', lineWidth: 2, lineStyle: 2, priceLineVisible: false, lastValueVisible: true, title: 'VWAP' }});
            vwapLine.setData(DATA.vwap);

            const stBull = chart.addLineSeries({{ color: '#00c853', lineWidth: 2, priceLineVisible: false, lastValueVisible: false }});
            stBull.setData(DATA.st_bull);

            const stBear = chart.addLineSeries({{ color: '#ff1744', lineWidth: 2, priceLineVisible: false, lastValueVisible: false }});
            stBear.setData(DATA.st_bear);

            const bbUp = chart.addLineSeries({{ color: 'rgba(41, 98, 255, 0.38)', lineWidth: 1, lineStyle: 1, priceLineVisible: false, lastValueVisible: false }});
            bbUp.setData(DATA.bb_up);

            const bbLo = chart.addLineSeries({{ color: 'rgba(41, 98, 255, 0.38)', lineWidth: 1, lineStyle: 1, priceLineVisible: false, lastValueVisible: false }});
            bbLo.setData(DATA.bb_lo);

            const state = {{ ema: true, vwap: true, st: true, bb: true, pat: true }};
            function toggleLayer(key) {{
              state[key] = !state[key];
              document.getElementById('btn-' + key).classList.toggle('active', state[key]);
              if (key === 'ema') {{
                ema9.applyOptions({{ visible: state.ema }});
                ema21.applyOptions({{ visible: state.ema }});
                ema50.applyOptions({{ visible: state.ema }});
              }} else if (key === 'vwap') {{
                vwapLine.applyOptions({{ visible: state.vwap }});
              }} else if (key === 'st') {{
                stBull.applyOptions({{ visible: state.st }});
                stBear.applyOptions({{ visible: state.st }});
              }} else if (key === 'bb') {{
                bbUp.applyOptions({{ visible: state.bb }});
                bbLo.applyOptions({{ visible: state.bb }});
              }} else if (key === 'pat') {{
                candleSeries.setMarkers(state.pat ? DATA.markers : []);
              }}
            }}

            // Real-time 1-second Candle Countdown Timer (just like Upstox's 02:57 timer!)
            function updateCountdown() {{
              const nowSec = Math.floor(Date.now() / 1000);
              const interval = DATA.interval_sec || 300;
              const rem = interval - (nowSec % interval);
              const mm = String(Math.floor(rem / 60)).padStart(2, '0');
              const ss = String(rem % 60).padStart(2, '0');
              document.getElementById('cd-badge').textContent = mm + ':' + ss;
            }}
            updateCountdown();
            setInterval(updateCountdown, 1000);

            window.addEventListener('resize', () => {{
              chart.applyOptions({{ width: box.clientWidth, height: box.clientHeight }});
            }});
          </script>
        </body>
        </html>
        """
        components.html(html_code, height=height + 4, scrolling=False)
    HAS_TV_CHART = True

try:
    from signal_core import compute_live_futures_vwap
except ImportError:
    def compute_live_futures_vwap(fut_5m=None, live_fut_tick=None) -> dict:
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
try:
    from upstox_oauth_ws import (
        ReadOnlyUpstox,
        UpstoxWebSocketV3Manager,
        build_oauth_login_url,
        compute_upstox_token_expiry,
        exchange_oauth_code_for_token,
        validate_oauth_state,
        send_telegram_alert,
        token_remaining_minutes,
    )
except ImportError:
    from upstox_oauth_ws import (
        ReadOnlyUpstox,
        UpstoxWebSocketV3Manager,
        build_oauth_login_url,
        compute_upstox_token_expiry,
        exchange_oauth_code_for_token,
        send_telegram_alert,
        token_remaining_minutes,
    )
    def validate_oauth_state(returned_state: str, expected_state: str) -> bool:
        import hmac
        return bool(returned_state and expected_state and hmac.compare_digest(str(returned_state), str(expected_state)))

APP_VERSION = "9.4.1-PRO"
IST = ZoneInfo("Asia/Kolkata")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# -------------------- HARDCODED SAFETY INTERLOCKS --------------------
LIVE_TRADING_ENABLED = False
REAL_ORDERS_ENABLED = False
PAPER_TRADING_ENABLED = True
assert LIVE_TRADING_ENABLED is False and REAL_ORDERS_ENABLED is False

st.set_page_config(page_title="NIFTY V9.1 PRO — Live Options Desk", page_icon="📈", layout="wide")


@st.cache_resource
def get_db() -> PersistentStore:
    return PersistentStore(DATA_DIR / "nifty_v90.db")


@st.cache_resource
def get_ws_manager() -> UpstoxWebSocketV3Manager:
    return UpstoxWebSocketV3Manager()


db = get_db()
ws_mgr = get_ws_manager()


def _secret(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key, default)
        return str(val).strip() if val is not None else default
    except Exception:
        return default


def now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Kolkata")


def get_active_token() -> str:
    sec_tok = _secret("UPSTOX_ACCESS_TOKEN", "")
    if sec_tok and sec_tok != "SET_LOCALLY_NEVER_COMMIT":
        return sec_tok
    return str(st.session_state.get("access_token", "")).strip()


def get_client() -> ReadOnlyUpstox | None:
    tok = get_active_token()
    if not tok:
        return None
    return ReadOnlyUpstox(tok)


def parse_candles(payload: dict) -> pd.DataFrame:
    rows = (payload.get("data") or {}).get("candles", [])
    if not rows:
        raise RuntimeError("No candle data returned by Upstox.")
    df = pd.DataFrame(rows)
    if df.shape[1] < 6:
        raise ValueError("Unexpected candle schema.")
    cols = ["timestamp", "open", "high", "low", "close", "volume", "oi"][: df.shape[1]]
    df = df.iloc[:, : len(cols)]
    df.columns = cols
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def resolve_nearest_nifty_future() -> dict | None:
    """Resolves the active Current Month NIFTY Futures contract from Upstox instrument master."""
    try:
        import requests
        url = "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        df = pd.read_json(io.BytesIO(resp.content), compression="gzip")
        x = df[
            (df["segment"].astype(str) == "NSE_FO")
            & (df["instrument_type"].astype(str) == "FUT")
            & (df["underlying_symbol"].astype(str) == "NIFTY")
        ].copy()
        if pd.api.types.is_numeric_dtype(x["expiry"]):
            x["exp_d"] = pd.to_datetime(x["expiry"], unit="ms", utc=True, errors="coerce").dt.date
        else:
            x["exp_d"] = pd.to_datetime(x["expiry"], utc=True, errors="coerce").dt.date
        today = datetime.now(IST).date()
        x = x.dropna(subset=["exp_d", "lot_size", "instrument_key"])
        x = x[(x["exp_d"] >= today) & (pd.to_numeric(x["lot_size"], errors="coerce") > 0)].sort_values("exp_d")
        if x.empty:
            return None
        r = x.iloc[0]
        return {
            "instrument_key": str(r["instrument_key"]).strip(),
            "trading_symbol": str(r["trading_symbol"]),
            "expiry": str(r["exp_d"]),
            "lot_size": int(r["lot_size"]),
        }
    except Exception:
        return None


def fetch_previous_day_levels(client: ReadOnlyUpstox, underlying_key: str) -> dict | None:
    try:
        today = datetime.now(IST).date()
        from_d = (today - timedelta(days=10)).isoformat()
        enc = quote(underlying_key, safe="")
        df = parse_candles(client.get(f"/v3/historical-candle/{enc}/days/1/{today.isoformat()}/{from_d}"))
        df["ts"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["ist_d"] = df["ts"].dt.tz_convert(IST).dt.date
        prev = df[df["ist_d"] < today].sort_values("ts")
        if prev.empty:
            return None
        r = prev.iloc[-1]
        return {
            "date": str(r["ist_d"]),
            "pdh": round(float(r["high"]), 2),
            "pdl": round(float(r["low"]), 2),
            "pdc": round(float(r["close"]), 2),
        }
    except Exception:
        return None


def fetch_combined_candles(client: ReadOnlyUpstox, instrument_key: str, interval: int, lookback_days: int = 7) -> pd.DataFrame:
    """Fetches multi-day historical candles + today's intraday candles and merges them cleanly."""
    enc = quote(instrument_key, safe="")
    today = datetime.now(IST).date()
    from_d = (today - timedelta(days=int(lookback_days))).isoformat()
    frames = []
    try:
        hist_payload = client.get(f"/v3/historical-candle/{enc}/minutes/{int(interval)}/{today.isoformat()}/{from_d}")
        frames.append(parse_candles(hist_payload))
    except Exception:
        pass
    try:
        intra_payload = client.get(f"/v3/historical-candle/intraday/{enc}/minutes/{int(interval)}")
        frames.append(parse_candles(intra_payload))
    except Exception:
        pass
    if not frames:
        raise RuntimeError(f"No {interval}m candle data returned for {instrument_key}.")
    merged = pd.concat(frames, ignore_index=True)
    return remove_incomplete_candle(merged, int(interval))


def resolve_option_expiries(client: ReadOnlyUpstox, underlying: str) -> tuple[list[str], list[dict]]:
    """Fetches official option contracts and returns sorted YYYY-MM-DD expiry dates."""
    contracts = client.get("/v2/option/contract", {"instrument_key": underlying}).get("data") or []
    if not contracts:
        raise RuntimeError("No option contracts returned by Upstox.")
    cdf = pd.DataFrame(contracts)
    cdf["exp_d"] = pd.to_datetime(cdf["expiry"], errors="coerce").dt.date
    today = datetime.now(IST).date()
    valid_dates = sorted(cdf.loc[cdf["exp_d"] >= today, "exp_d"].dropna().unique())
    if not valid_dates:
        raise RuntimeError("No active future NIFTY option expiries found.")
    return [d.isoformat() for d in valid_dates], contracts


def load_chain(client: ReadOnlyUpstox, underlying: str, expiry: str) -> pd.DataFrame:
    payload = client.get("/v2/option/chain", {"instrument_key": underlying, "expiry_date": str(expiry)})
    rows = []
    for item in payload.get("data", []):
        for side, key in [("CE", "call_options"), ("PE", "put_options")]:
            opt = item.get(key) or {}
            md = opt.get("market_data") or {}
            gr = opt.get("option_greeks") or {}
            rows.append({
                "expiry": str(item.get("expiry", expiry)),
                "underlying_spot_price": item.get("underlying_spot_price"),
                "strike": item.get("strike_price"),
                "option_type": side,
                "ltp": md.get("ltp"),
                "prev_close": md.get("close_price", md.get("cp")),
                "oi": md.get("oi"),
                "prev_oi": md.get("prev_oi"),
                "volume": md.get("volume"),
                "bid_price": md.get("bid_price"),
                "ask_price": md.get("ask_price"),
                "delta": gr.get("delta"),
                "theta": gr.get("theta"),
                "iv": gr.get("iv"),
                "instrument_key": opt.get("instrument_key"),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Option chain empty.")
    for c in ["strike", "ltp", "prev_close", "oi", "prev_oi", "volume", "bid_price", "ask_price", "delta", "theta", "iv"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["oi_change"] = df["oi"] - df["prev_oi"]
    df["price_change"] = df["ltp"] - df["prev_close"]
    return df


def fetch_exact_charges(client: ReadOnlyUpstox | None, instrument_key: str, qty: int, entry: float, exit_px: float) -> float:
    if client is None or not str(instrument_key).startswith("NSE_FO|"):
        return 45.0
    try:
        b = client.get("/v2/charges/brokerage", {
            "instrument_token": instrument_key,
            "quantity": int(qty),
            "product": "I",
            "transaction_type": "BUY",
            "price": float(entry),
        }).get("data") or {}
        s = client.get("/v2/charges/brokerage", {
            "instrument_token": instrument_key,
            "quantity": int(qty),
            "product": "I",
            "transaction_type": "SELL",
            "price": float(exit_px),
        }).get("data") or {}
        tot = float((b.get("charges") or b).get("total", 0) or 0) + float((s.get("charges") or s).get("total", 0) or 0)
        return round(tot, 2) if tot > 0 else 45.0
    except Exception:
        return 45.0


def fetch_live_spot_and_future_quotes(
    client: ReadOnlyUpstox,
    underlying_key: str,
    fut_key: Optional[str],
    ws_ticks: dict[str, dict],
) -> tuple[dict, dict]:
    """
    Returns (spot_tick, fut_tick) using live WebSocket V3 ticks first, and seamlessly
    falling back to Upstox /v2/market-quote/quotes if WS has not yet received a frame
    or lacks Futures average_price (VWAP).
    """
    spot_t = dict(ws_ticks.get(underlying_key) or {})
    fut_t = dict(ws_ticks.get(fut_key) or {}) if fut_key else {}

    need_rest = (float(spot_t.get("ltp") or 0.0) <= 0.0) or (fut_key and float(fut_t.get("ltp") or 0.0) <= 0.0)
    if need_rest:
        keys = [underlying_key] + ([fut_key] if fut_key else [])
        try:
            payload = client.get("/v2/market-quote/quotes", {"instrument_key": ",".join(keys)})
            data = payload.get("data") or {}
            for _, node in data.items():
                if not isinstance(node, dict):
                    continue
                tok = str(node.get("instrument_token") or "")
                ltp = float(node.get("last_price") or 0.0)
                ohlc = node.get("ohlc") or {}
                cp = float(ohlc.get("close") or node.get("net_change") or 0.0)
                atp = float(node.get("average_price") or 0.0)
                vol = int(node.get("volume") or 0)
                oi = float(node.get("oi") or 0.0)
                depth = node.get("depth") or {}
                buys = depth.get("buy") or []
                sells = depth.get("sell") or []
                bp = float(buys[0].get("price") or 0.0) if buys else 0.0
                ap = float(sells[0].get("price") or 0.0) if sells else 0.0

                if tok == underlying_key and ltp > 0:
                    spot_t.update({"instrument_key": underlying_key, "ltp": ltp, "cp": cp})
                elif fut_key and tok == fut_key and ltp > 0:
                    fut_t.update({
                        "instrument_key": fut_key,
                        "ltp": ltp,
                        "cp": cp,
                        "atp": atp,
                        "volume": vol,
                        "oi": oi,
                        "bid_price": bp,
                        "ask_price": ap,
                    })
        except Exception:
            pass
    return spot_t, fut_t


def run_full_signal_evaluation(
    client: ReadOnlyUpstox,
    underlying: str,
    expiry_choice: str,
    require_oi_gate: bool,
    risk_budget: float,
    max_spread: float,
    tg_token: str = "",
    tg_chat: str = "",
    force_manual: bool = False,
):
    """
    Fetches 5m/15m candles, Futures 1m->5m OI & VWAP, PDH/PDL, and Option Chain,
    and evaluates V9.2 signal with strict anti-spam candle-close & 15-minute cooldown lock.
    """
    c5 = fetch_combined_candles(client, underlying, interval=5, lookback_days=7)
    latest_bar_ts = pd.to_datetime(c5.iloc[-1]["timestamp"], utc=True).isoformat() if not c5.empty else ""

    # If auto-refreshing (not manual click) and no new 5-minute candle has closed yet, skip re-alerting
    if not force_manual and latest_bar_ts and st.session_state.get("last_evaluated_bar_ts") == latest_bar_ts:
        return

    c15 = fetch_combined_candles(client, underlying, interval=15, lookback_days=10)

    fut_meta = resolve_nearest_nifty_future()
    fut_5m = pd.DataFrame()
    if fut_meta:
        try:
            f_enc = quote(fut_meta["instrument_key"], safe="")
            raw_f1 = parse_candles(client.get(f"/v3/historical-candle/intraday/{f_enc}/minutes/1"))
            fut_5m = resample_futures_oi(remove_incomplete_candle(raw_f1, 1), target_minutes=5)
        except Exception:
            fut_5m = pd.DataFrame()

    prev_day = fetch_previous_day_levels(client, underlying)
    exp_dates, all_contracts = resolve_option_expiries(client, underlying)
    exp_idx = 0 if "Current" in expiry_choice else (1 if "Next" in expiry_choice else 2)
    selected_expiry = exp_dates[min(exp_idx, len(exp_dates) - 1)]
    contracts = [c for c in all_contracts if str(c.get("expiry", "")).startswith(selected_expiry)]
    chain_df = load_chain(client, underlying, selected_expiry)

    ind5 = indicators(c5, futures_df=fut_5m)
    sig = signal_engine(
        c5,
        c15,
        chain=chain_df,
        prev_chain=st.session_state.get("prev_chain"),
        fut_5m=fut_5m,
        require_oi_confirmation=require_oi_gate,
    )

    st.session_state["prev_chain"] = chain_df.copy()
    st.session_state["candles"] = ind5
    st.session_state["candles15"] = c15
    st.session_state["fut_5m"] = fut_5m
    st.session_state["fut_meta"] = fut_meta
    st.session_state["prev_day"] = prev_day
    st.session_state["chain"] = chain_df
    st.session_state["contracts"] = contracts
    st.session_state["last_evaluated_bar_ts"] = latest_bar_ts
    st.session_state["last_full_eval_ist"] = now_ist().strftime("%H:%M:%S IST")

    spot_now = float(ind5.iloc[-1]["close"])
    now_dt = datetime.now(IST)

    # Check if an active locked signal is still within its 15-minute cooldown window
    locked = st.session_state.get("locked_signal")
    if locked and not force_manual:
        lock_until = pd.to_datetime(locked.get("lock_until_ist"))
        same_dir_or_chop = sig.get("decision") in (locked.get("decision"), "NO TRADE")
        if now_dt < lock_until and same_dir_or_chop:
            # Keep the locked strike & levels stable so it never flip-flops every few seconds
            st.session_state["signal"] = locked["signal"]
            st.session_state["auto_pick"] = locked["pick"]
            return

    st.session_state["signal"] = sig
    db.log_signal_evaluation(sig, spot_now)

    if sig.get("decision") in ("BUY CALL", "BUY PUT"):
        wanted_side = "CE" if sig["decision"] == "BUY CALL" else "PE"
        matching = [c for c in contracts if str(c.get("instrument_type")).upper() == wanted_side]
        lot_sz = int(matching[0].get("lot_size", 0)) if matching else 0
        pick = candidate_picker(
            chain_df,
            spot_now,
            wanted_side,
            lot_sz,
            risk_budget,
            max_spread,
            sig.get("invalidation"),
            sig.get("target_underlying"),
            sig.get("underlying_entry"),
        )
        st.session_state["auto_pick"] = pick

        # Lock this confirmed signal + exact ATM strike for 15 minutes to prevent duplicate spam
        lock_exp = (now_dt + timedelta(minutes=15)).isoformat()
        st.session_state["locked_signal"] = {
            "decision": sig["decision"],
            "signal": sig,
            "pick": pick,
            "locked_at_ist": now_dt.strftime("%H:%M:%S IST"),
            "lock_until_ist": lock_exp,
        }

        if pick and tg_token and tg_chat:
            # Deduplicate strictly by direction + 30-min time bucket (NEVER by fluctuating strike!)
            bucket_30m = f"{now_dt.strftime('%Y%m%d_%H')}_{now_dt.minute // 30}"
            sig_dedup = f"{sig['decision']}_{bucket_30m}"
            if st.session_state.get("last_tg_sig_key") != sig_dedup:
                ok_s, _ = send_telegram_alert(
                    tg_token,
                    tg_chat,
                    f"🚀 *NIFTY V9.2 VERIFIED SIGNAL: {sig['decision']}*\n"
                    f"Exact ATM Strike: `{int(pick['strike'])} {wanted_side}` ({pick.get('moneyness_label', 'ATM')})\n"
                    f"Entry: `₹{pick['entry_reference']}` | SL: `₹{pick['stop_reference']}` | Target: `₹{pick['target_reference']}`\n"
                    f"Delta: `{pick.get('delta')}` | 1-Lot Risk: `₹{pick.get('risk_per_lot_est', pick['total_risk_est']):.0f}`\n"
                    f"_(Locked for 15 mins — no duplicate alerts)_",
                )
                if ok_s:
                    st.session_state["last_tg_sig_key"] = sig_dedup
    else:
        st.session_state["auto_pick"] = None




import threading as _th

class BackgroundTelegramMonitor:
    """
    Runs a lightweight background daemon thread inside the Streamlit server process.
    When enabled with an active Upstox token + Telegram credentials, it periodically
    evaluates candles/OI/signals and syncs OPEN paper trades, sending Telegram alerts
    even after the user locks their iPhone screen or switches away from the browser.
    Note: Free/idle Streamlit Cloud containers may sleep after inactivity, and daily
    Upstox tokens expire at 03:30 AM IST.
    """

    def __init__(self):
        import threading as _th
        self._lock = _th.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = _th.Event()
        self._running = False
        self._last_check_ist = ""
        self._last_status = "STOPPED"
        self._last_error = ""
        self._alerts_sent = 0
        self._config: dict = {}

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "status": self._last_status,
                "last_check_ist": self._last_check_ist,
                "last_error": self._last_error,
                "alerts_sent": self._alerts_sent,
            }

    def start_or_update(
        self,
        token: str,
        underlying: str,
        expiry_choice: str,
        require_oi_gate: bool,
        risk_budget: float,
        max_spread: float,
        tg_token: str,
        tg_chat: str,
        interval_sec: int = 60,
        db_path: Path = Path("data/nifty_v90.db"),
    ):
        if not token or not tg_token or not tg_chat:
            with self._lock:
                self._last_error = "Upstox token, Telegram Bot Token, and Chat ID are all required."
                self._last_status = "MISSING_CREDENTIALS"
            return

        with self._lock:
            self._config = {
                "token": token.strip(),
                "underlying": underlying.strip(),
                "expiry_choice": expiry_choice,
                "require_oi_gate": bool(require_oi_gate),
                "risk_budget": float(risk_budget),
                "max_spread": float(max_spread),
                "tg_token": tg_token.strip(),
                "tg_chat": str(tg_chat).strip(),
                "interval_sec": max(30, int(interval_sec)),
                "db_path": Path(db_path),
            }
            if self._running and self._thread and self._thread.is_alive():
                self._last_status = "RUNNING_BG_MONITOR"
                self._last_error = ""
                return
            self._stop_event.clear()
            self._running = True
            self._last_status = "STARTING_BG_MONITOR"
            self._last_error = ""

        def _worker():
            last_bar_seen = ""
            last_tg_bucket = ""
            prev_chain_bg = None
            while not self._stop_event.is_set():
                with self._lock:
                    cfg = dict(self._config)
                now_local = datetime.now(IST)
                try:
                    client_bg = ReadOnlyUpstox(cfg["token"])
                    store_bg = PersistentStore(cfg["db_path"])
                    ws_ticks_bg = ws_mgr.get_latest_ticks()

                    # 1. Sync OPEN paper trades (Trailing SL & Auto-Target/SL alerts)
                    sync_bg = store_bg.sync_open_trades_with_quotes(
                        live_quotes=ws_ticks_bg,
                        chain=None,
                        charges_fn=lambda ikey, qty, en, ex: fetch_exact_charges(client_bg, ikey, qty, en, ex),
                    )
                    for ev in sync_bg.get("events", []):
                        ok_e, _ = send_telegram_alert(
                            cfg["tg_token"],
                            cfg["tg_chat"],
                            f"🔔 *NIFTY V9.4.1 Paper Trade Update*\n`{ev}`",
                        )
                        if ok_e:
                            with self._lock:
                                self._alerts_sent += 1

                    # 2. Evaluate new completed 5m candle during NSE market hours
                    if now_local.weekday() < 5 and dt_time(9, 15) <= now_local.time() <= dt_time(15, 35):
                        c5_bg = fetch_combined_candles(client_bg, cfg["underlying"], interval=5, lookback_days=7)
                        bar_ts = pd.to_datetime(c5_bg.iloc[-1]["timestamp"], utc=True).isoformat() if not c5_bg.empty else ""
                        if bar_ts and bar_ts != last_bar_seen:
                            c15_bg = fetch_combined_candles(client_bg, cfg["underlying"], interval=15, lookback_days=10)
                            fut_m = resolve_nearest_nifty_future()
                            fut_5m_bg = pd.DataFrame()
                            if fut_m:
                                try:
                                    f_enc = quote(fut_m["instrument_key"], safe="")
                                    raw_f1 = parse_candles(client_bg.get(f"/v3/historical-candle/intraday/{f_enc}/minutes/1"))
                                    fut_5m_bg = resample_futures_oi(remove_incomplete_candle(raw_f1, 1), target_minutes=5)
                                except Exception:
                                    fut_5m_bg = pd.DataFrame()

                            exp_dates_bg, all_c_bg = resolve_option_expiries(client_bg, cfg["underlying"])
                            e_idx = 0 if "Current" in cfg["expiry_choice"] else (1 if "Next" in cfg["expiry_choice"] else 2)
                            sel_exp = exp_dates_bg[min(e_idx, len(exp_dates_bg) - 1)]
                            contracts_bg = [c for c in all_c_bg if str(c.get("expiry", "")).startswith(sel_exp)]
                            chain_bg = load_chain(client_bg, cfg["underlying"], sel_exp)

                            ind5_bg = indicators(c5_bg, futures_df=fut_5m_bg)
                            try:
                                from upstox_oauth_ws import validate_tick_freshness as _vtf_bg
                            except ImportError:
                                _vtf_bg = None

                            vix_tick_bg = ws_ticks_bg.get("NSE_INDEX|India VIX")
                            vix_val_bg = None
                            if _vtf_bg and vix_tick_bg and _vtf_bg(vix_tick_bg, 30)[0]:
                                vix_val_bg = float(vix_tick_bg["ltp"])

                            if _vtf_bg and ws_ticks_bg and not chain_bg.empty:
                                for idx_b, row_b in chain_bg.iterrows():
                                    tk_b = ws_ticks_bg.get(str(row_b.get("instrument_key") or ""))
                                    if tk_b and _vtf_bg(tk_b, 30)[0]:
                                        for col_b, key_b in [
                                            ("ltp", "ltp"), ("oi", "oi"), ("delta", "delta"), ("iv", "iv"),
                                            ("bid_price", "bid_price"), ("ask_price", "ask_price"),
                                            ("bid_qty", "bid_qty"), ("ask_qty", "ask_qty"),
                                        ]:
                                            val_b = tk_b.get(key_b)
                                            if finite(val_b) and float(val_b) > 0:
                                                chain_bg.at[idx_b, col_b] = float(val_b)

                            sig_bg = signal_engine(
                                c5_bg,
                                c15_bg,
                                chain=chain_bg,
                                prev_chain=prev_chain_bg,
                                fut_5m=fut_5m_bg,
                                require_oi_confirmation=cfg["require_oi_gate"],
                                vix=vix_val_bg,
                            )
                            prev_chain_bg = chain_bg.copy()
                            last_bar_seen = bar_ts
                            spot_bg = float(ind5_bg.iloc[-1]["close"])
                            store_bg.log_signal_evaluation(sig_bg, spot_bg)

                            if sig_bg.get("decision") in ("BUY CALL", "BUY PUT"):
                                wanted_s = "CE" if sig_bg["decision"] == "BUY CALL" else "PE"
                                c_by_k = {str(c.get("instrument_key")): c for c in contracts_bg if c.get("instrument_key")}
                                chain_bg["lot_size"] = chain_bg["instrument_key"].map(
                                    lambda k: int(c_by_k.get(str(k), {}).get("lot_size") or 0)
                                )
                                lot_rows = [c for c in contracts_bg if str(c.get("instrument_type")).upper() == wanted_s and int(c.get("lot_size") or 0) > 0]
                                lot_sz_bg = int(lot_rows[0]["lot_size"]) if lot_rows else 0
                                pick_bg = candidate_picker(
                                    chain_bg,
                                    spot_bg,
                                    wanted_s,
                                    lot_sz_bg,
                                    cfg["risk_budget"],
                                    cfg["max_spread"],
                                    sig_bg.get("invalidation"),
                                    sig_bg.get("target_underlying"),
                                    sig_bg.get("underlying_entry"),
                                )
                                bucket_30m = f"{now_local.strftime('%Y%m%d_%H')}_{now_local.minute // 30}"
                                dedup_key = f"{sig_bg['decision']}_{bucket_30m}"
                                if pick_bg and dedup_key != last_tg_bucket:
                                    ok_s, _ = send_telegram_alert(
                                        cfg["tg_token"],
                                        f"🚀 *NIFTY V9.4.1 BG SIGNAL: {sig_bg['decision']}*\n"
                                        f"Strike: `{int(pick_bg['strike'])} {wanted_s}` ({pick_bg.get('moneyness_label', 'ATM')})\n"
                                        f"Entry: `₹{pick_bg['entry_reference']}` | SL: `₹{pick_bg['stop_reference']}` | Target: `₹{pick_bg['target_reference']}`\n"
                                        f"1-Lot Risk: `₹{pick_bg.get('risk_per_lot_est', pick_bg['total_risk_est']):.0f}`",
                                    )
                                    if ok_s:
                                        last_tg_bucket = dedup_key
                                        with self._lock:
                                            self._alerts_sent += 1

                    with self._lock:
                        self._last_check_ist = now_local.strftime("%H:%M:%S IST")
                        self._last_status = "RUNNING_BG_MONITOR"
                        self._last_error = ""
                except Exception as exc:
                    with self._lock:
                        self._last_check_ist = now_local.strftime("%H:%M:%S IST")
                        self._last_error = str(exc)[:180]
                        self._last_status = "BG_ERROR_RETRYING"

                self._stop_event.wait(cfg["interval_sec"])

            with self._lock:
                self._running = False
                self._last_status = "STOPPED"

        self._thread = _th.Thread(target=_worker, name="nifty-bg-tg-monitor", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        with self._lock:
            self._running = False
            self._last_status = "STOPPED"


@st.cache_resource
def get_bg_monitor() -> BackgroundTelegramMonitor:
    return BackgroundTelegramMonitor()


# -------------------- OAUTH CALLBACK HANDLER --------------------
qp = st.query_params
if "code" in qp and qp.get("code"):
    auth_code = str(qp.get("code"))
    returned_state = str(qp.get("state", ""))
    expected_state = str(st.session_state.get("oauth_expected_state", ""))
    api_key = _secret("UPSTOX_API_KEY", st.session_state.get("oauth_api_key", ""))
    api_secret = _secret("UPSTOX_API_SECRET", st.session_state.get("oauth_api_secret", ""))
    redirect_uri = _secret("UPSTOX_REDIRECT_URI", st.session_state.get("oauth_redirect_uri", ""))

    if expected_state and returned_state and not validate_oauth_state(returned_state, expected_state):
        st.error("OAuth state mismatch detected; login aborted for security.")
    elif api_key and api_secret and redirect_uri:
        try:
            tok_info = exchange_oauth_code_for_token(auth_code, api_key, api_secret, redirect_uri)
            st.session_state["access_token"] = tok_info["access_token"]
            st.session_state["token_expires_at_ist"] = tok_info["expires_at_ist"]
            st.session_state["oauth_user_info"] = f"{tok_info.get('user_name')} ({tok_info.get('user_id')})"
            st.query_params.clear()
            st.toast("Upstox OAuth Login Successful!", icon="✅")
        except Exception as exc:
            st.error(f"OAuth callback exchange error: {exc}")
    else:
        st.warning(f"OAuth code received (`{auth_code[:8]}...`), enter API Key, Secret & Redirect URI in Tab 6 to complete exchange.")


# -------------------- HEADER & DB RECOVERY NOTICE --------------------
st.title("📈 NIFTY V9.1 PRO — Live Options Trading Desk")
st.caption("Auto-Live Spot & Current Month Future VWAP • WebSocket V3 • OAuth 2.0 • OI-Confirmed MTF Signals • Paper Only")

if db.recovery_notice:
    st.warning(f"Database Recovery Notice: {db.recovery_notice}")

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.header("🔐 Connection & Safety")
    st.success("LIVE_TRADING_ENABLED = False\n\nREAL_ORDERS_ENABLED = False")

    token_input = st.text_input(
        "Upstox Access Token (session memory)",
        type="password",
        help="Store UPSTOX_ACCESS_TOKEN in Streamlit Secrets or login via OAuth in Tab 6.",
    )
    if token_input:
        st.session_state["access_token"] = token_input.strip()
        if "token_expires_at_ist" not in st.session_state:
            st.session_state["token_expires_at_ist"] = compute_upstox_token_expiry().isoformat()

    rem_min = token_remaining_minutes(st.session_state.get("token_expires_at_ist"))
    if get_active_token():
        exp_lbl = f" (~{int(rem_min)}m left until 03:30 IST)" if rem_min is not None and rem_min > 0 else ""
        st.caption(f"Token Active{exp_lbl}")

    consent = st.checkbox("I explicitly authorize read-only Upstox API requests for this session.")

    st.divider()
    st.subheader("⚡ Real-Time Auto-Stream Settings")
    live_auto_stream = st.toggle("🟢 Auto-Update Spot & Future VWAP Live", value=True)
    live_tick_sec = st.selectbox("Live Ticker Speed (Seconds)", [2, 3, 5, 10], index=1)
    auto_eval_signal = st.toggle("🔄 Auto-Refresh Full Signal (Every 45s)", value=False)

    st.divider()
    st.subheader("⚙️ Strategy & Risk Controls")
    underlying = st.text_input("NIFTY Underlying Key", "NSE_INDEX|Nifty 50")
    require_oi_gate = st.checkbox("Enforce OI Confirmation in Signal (PCR + 3+3 Vote + Walls)", value=True)
    max_spread = st.slider("Max Option Bid/Ask Spread (%)", 0.1, 3.0, 0.75, 0.05)
    risk_budget = st.number_input("Max Risk Per Trade (₹)", min_value=100, max_value=100000, value=650, step=50)
    allow_after_loss_limit = st.checkbox("Allow Paper Trades After Loss Limit (Accuracy Testing)", value=True)

    st.divider()
    with st.expander("📲 Telegram Phone Alerts"):
        tg_token = _secret("TELEGRAM_BOT_TOKEN") or _secret("telegram_bot_token") or st.text_input("Bot Token", type="password")
        tg_chat = _secret("TELEGRAM_CHAT_ID") or _secret("telegram_chat_id") or st.text_input("Chat ID")
        bg_mon = get_bg_monitor()
        bg_enable = st.checkbox("🌙 Keep Sending Telegram Alerts When Phone Screen Is Locked", value=True)
        bg_interval = st.selectbox("Background Check Interval", [60, 120, 180, 300], index=0)
        if bg_enable and get_active_token() and tg_token and tg_chat:
            bg_mon.start_or_update(
                token=get_active_token(),
                underlying=underlying,
                expiry_choice=st.session_state.get("selected_expiry_choice", "Current Expiry (Nearest)"),
                require_oi_gate=require_oi_gate,
                risk_budget=risk_budget,
                max_spread=max_spread,
                tg_token=tg_token,
                tg_chat=tg_chat,
                interval_sec=int(bg_interval),
                db_path=DATA_DIR / "nifty_v90.db",
            )
        bg_snap = bg_mon.snapshot()
        st.caption(f"BG Monitor: `{bg_snap['status']}` | Last: `{bg_snap['last_check_ist'] or 'Waiting'}` | Alerts: `{bg_snap['alerts_sent']}`")
        if bg_snap["last_error"]:
            st.caption(f"BG Note: {bg_snap['last_error']}")
        if st.button("⏹️ Stop Background Screen-Lock Monitor", use_container_width=True):
            bg_mon.stop()
            st.toast("Background Telegram monitor stopped.")

        if st.button("Send Test Alert", use_container_width=True):
            ok_t, msg_t = send_telegram_alert(tg_token, tg_chat, "✅ *NIFTY V9.1 PRO*: Connected & Ready!")
            st.success("Sent!") if ok_t else st.error(msg_t)

client = get_client()
fut_meta_global = resolve_nearest_nifty_future() if (consent and client) else None
if fut_meta_global:
    st.session_state["fut_meta"] = fut_meta_global



def render_fut_vwap_mini_chart(
    fut_5m: pd.DataFrame | None,
    fut_ltp: float,
    fut_vwap: float,
    spot_ltp: float,
    spot_open: float | None = None,
    fut_sym: str = "NIFTY FUT",
):
    """
    Renders a single clean mini chart with ONLY the 3 lines (Nifty 50, Nifty 50 Fut, VWAP),
    Red/Green directional gap arrow, and direct point labels at the right end of each line.
    No separate panel below the chart.
    """
    today_str = now_ist().date().isoformat()
    history_key = f"fut_vwap_15m_hist_{today_str}"
    spot_log_key = f"nifty_spot_15m_hist_{today_str}"

    spot_log: dict[str, float] = dict(st.session_state.get(spot_log_key) or {})
    if "candles15" in st.session_state and st.session_state["candles15"] is not None and not st.session_state["candles15"].empty:
        c15_df = st.session_state["candles15"].copy()
        c15_df["timestamp"] = pd.to_datetime(c15_df["timestamp"], utc=True, errors="coerce")
        c15_df = c15_df.dropna(subset=["timestamp"]).sort_values("timestamp")
        c15_day = c15_df[c15_df["timestamp"].dt.tz_convert(IST).dt.date == now_ist().date()]
        for ts_c, cl_c in zip(c15_day["timestamp"], c15_day["close"]):
            if finite(cl_c) and float(cl_c) > 0:
                spot_log[ts_c.tz_convert(IST).strftime("%H:%M")] = round(float(cl_c), 2)
    elif "candles" in st.session_state and st.session_state["candles"] is not None and not st.session_state["candles"].empty:
        c5_df = st.session_state["candles"].copy()
        c5_df["timestamp"] = pd.to_datetime(c5_df["timestamp"], utc=True, errors="coerce")
        c5_df = c5_df.dropna(subset=["timestamp"]).sort_values("timestamp")
        c5_day = c5_df[c5_df["timestamp"].dt.tz_convert(IST).dt.date == now_ist().date()]
        for ts_c, cl_c in zip(c5_day["timestamp"], c5_day["close"]):
            if finite(cl_c) and float(cl_c) > 0:
                spot_log[ts_c.tz_convert(IST).strftime("%H:%M")] = round(float(cl_c), 2)

    t_now_str = now_ist().strftime("%H:%M:%S")
    if finite(spot_ltp) and float(spot_ltp) > 0:
        spot_log[t_now_str] = round(float(spot_ltp), 2)
    st.session_state[spot_log_key] = spot_log

    hist = list(st.session_state.get(history_key) or [])
    if fut_5m is not None and not fut_5m.empty and {"timestamp", "high", "low", "close", "volume"}.issubset(fut_5m.columns):
        f_df = fut_5m.copy()
        f_df["timestamp"] = pd.to_datetime(f_df["timestamp"], utc=True, errors="coerce")
        f_df = f_df.dropna(subset=["timestamp"]).sort_values("timestamp")
        f_day = f_df[f_df["timestamp"].dt.tz_convert(IST).dt.date == now_ist().date()].copy()
        if not f_day.empty:
            f_idx = f_day.set_index("timestamp")
            agg_spec = {"high": "max", "low": "min", "close": "last", "volume": "sum"}
            if "oi" in f_idx.columns:
                agg_spec["oi"] = "last"
            f15 = f_idx.resample("15min", label="left", closed="left").agg(agg_spec).dropna(subset=["close"]).reset_index()
            if not f15.empty:
                tp15 = (
                    pd.to_numeric(f15["high"], errors="coerce")
                    + pd.to_numeric(f15["low"], errors="coerce")
                    + pd.to_numeric(f15["close"], errors="coerce")
                ) / 3.0
                vol15 = pd.to_numeric(f15["volume"], errors="coerce").fillna(0.0)
                c_pv15 = (tp15 * vol15).cumsum()
                c_vol15 = vol15.cumsum()
                seeded15 = []
                for ts_v, cl_v, pv_v, v_v in zip(f15["timestamp"], f15["close"], c_pv15, c_vol15):
                    if finite(cl_v) and finite(pv_v) and float(v_v) > 0:
                        hm15 = ts_v.tz_convert(IST).strftime("%H:%M")
                        sp_val = spot_log.get(hm15)
                        if sp_val is None and finite(spot_ltp) and float(spot_ltp) > 0:
                            sp_val = round(float(spot_ltp), 2)
                        seeded15.append({
                            "time_ist": hm15,
                            "fut_px": round(float(cl_v), 2),
                            "vwap_px": round(float(pv_v) / float(v_v), 2),
                            "spot_px": sp_val,
                        })
                if seeded15:
                    hist = seeded15[-40:]

    if finite(fut_ltp) and float(fut_ltp) > 0 and finite(fut_vwap) and float(fut_vwap) > 0:
        sp_now_val = round(float(spot_ltp), 2) if (finite(spot_ltp) and float(spot_ltp) > 0) else None
        last_pt = {
            "time_ist": t_now_str,
            "fut_px": round(float(fut_ltp), 2),
            "vwap_px": round(float(fut_vwap), 2),
            "spot_px": sp_now_val,
        }
        if hist and hist[-1]["time_ist"] == t_now_str:
            hist[-1] = last_pt
        else:
            hist = (hist + [last_pt])[-50:]

    st.session_state[history_key] = hist

    if len(hist) >= 2:
        h_df = pd.DataFrame(hist)
        fig = go.Figure()
        if "spot_px" in h_df.columns and pd.to_numeric(h_df["spot_px"], errors="coerce").notna().any():
            fig.add_trace(go.Scatter(
                x=h_df["time_ist"],
                y=pd.to_numeric(h_df["spot_px"], errors="coerce"),
                mode="lines+markers",
                marker=dict(size=4),
                name="Nifty 50",
                connectgaps=True,
                line=dict(width=2.2, color="#131722"),
            ))
        fig.add_trace(go.Scatter(
            x=h_df["time_ist"],
            y=pd.to_numeric(h_df["fut_px"], errors="coerce"),
            mode="lines+markers",
            marker=dict(size=4),
            name="Nifty 50 Fut",
            line=dict(width=2.2, color="#2962ff"),
        ))
        fig.add_trace(go.Scatter(
            x=h_df["time_ist"],
            y=pd.to_numeric(h_df["vwap_px"], errors="coerce"),
            mode="lines",
            name="VWAP",
            line=dict(width=2.0, color="#e91e63"),
        ))

        x_end = h_df["time_ist"].iloc[-1]
        if finite(spot_ltp) and float(spot_ltp) > 0 and finite(fut_vwap) and float(fut_vwap) > 0:
            if float(fut_vwap) > float(spot_ltp):
                fig.add_annotation(
                    x=x_end, y=float(fut_vwap), ax=x_end, ay=float(spot_ltp),
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2.4, arrowcolor="#d32f2f",
                )
            elif float(fut_vwap) < float(spot_ltp):
                fig.add_annotation(
                    x=x_end, y=float(spot_ltp), ax=x_end, ay=float(fut_vwap),
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2.4, arrowcolor="#089981",
                )

        # Direct point text annotations on the right side of the 3 graph lines
        if finite(fut_vwap) and float(fut_vwap) > 0:
            fig.add_annotation(
                x=x_end, y=float(fut_vwap), text=f" {float(fut_vwap):.0f}",
                showarrow=False, xanchor="left", yanchor="middle",
                font=dict(size=11, color="#e91e63", family="sans-serif"),
            )
        if finite(fut_ltp) and float(fut_ltp) > 0:
            fig.add_annotation(
                x=x_end, y=float(fut_ltp), text=f" {float(fut_ltp):.0f}",
                showarrow=False, xanchor="left", yanchor="middle",
                font=dict(size=11, color="#2962ff", family="sans-serif"),
            )
        if finite(spot_ltp) and float(spot_ltp) > 0:
            fig.add_annotation(
                x=x_end, y=float(spot_ltp), text=f" {float(spot_ltp):.0f}",
                showarrow=False, xanchor="left", yanchor="middle",
                font=dict(size=11, color="#131722", family="sans-serif"),
            )

        fig.update_layout(
            uirevision="mini_chart_3lines_clean_v3",
            height=220,
            margin=dict(l=6, r=52, t=10, b=6),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#f0f3fa", autorange=True, tickformat=".0f"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.caption("Live data collect ho reha hai...")


# -------------------- LIVE AUTO-UPDATING TICKER BAR (SPOT + CURRENT MONTH FUTURE VWAP) --------------------
def render_live_ticker_bar():
    if not (consent and client):
        st.info("Sidebar (`>>`) khol ke Upstox Token pao te Read-Only Consent tick karo — Spot te Current Month Future VWAP apne aap live chalange.")
        return

    fut_meta = st.session_state.get("fut_meta") or resolve_nearest_nifty_future()
    fut_key = fut_meta["instrument_key"] if fut_meta else None
    fut_sym = fut_meta["trading_symbol"] if fut_meta else "NIFTY FUT"

    # Auto-connect WebSocket V3 in background for Spot + Current Month Future + India VIX + Open Trades
    ws_stat = ws_mgr.status_snapshot()
    if live_auto_stream and ws_stat["status"] in ("DISCONNECTED", "STOPPED") and not st.session_state.get("ws_auto_attempted"):
        st.session_state["ws_auto_attempted"] = True
        try:
            sub_keys = [underlying, "NSE_INDEX|India VIX"]
            if fut_key:
                sub_keys.append(fut_key)
            open_df = db.load_paper_trades()
            for ik in open_df.loc[open_df["status"] == "OPEN", "instrument_key"].dropna().unique():
                sub_keys.append(str(ik))
            ws_mgr.start(get_active_token(), list(dict.fromkeys(sub_keys)), mode="full")
        except Exception:
            pass

    ws_ticks = ws_mgr.get_latest_ticks()
    spot_t, fut_t = fetch_live_spot_and_future_quotes(client, underlying, fut_key, ws_ticks)

    spot_ltp = float(spot_t.get("ltp") or 0.0)
    spot_cp = float(spot_t.get("cp") or 0.0)
    if spot_ltp <= 0 and "candles" in st.session_state and not st.session_state["candles"].empty:
        spot_ltp = float(st.session_state["candles"].iloc[-1]["close"])

    spot_chg = round(spot_ltp - spot_cp, 2) if (spot_ltp > 0 and spot_cp > 0) else None
    spot_delta_str = f"{spot_chg:+.2f} pts" if spot_chg is not None else "LIVE"

    vwap_info = compute_live_futures_vwap(fut_5m=st.session_state.get("fut_5m"), live_fut_tick=fut_t)
    fut_vwap = vwap_info["fut_vwap"]
    fut_ltp = vwap_info["fut_ltp"]
    diff_vwap = vwap_info["diff_from_vwap"]

    st.session_state["live_spot_ltp"] = spot_ltp
    st.session_state["live_fut_vwap"] = fut_vwap
    st.session_state["live_fut_ltp"] = fut_ltp

    # Sync OPEN paper trades automatically on every live tick
    sync_out = db.sync_open_trades_with_quotes(
        live_quotes=ws_ticks,
        chain=st.session_state.get("chain"),
        charges_fn=lambda ikey, qty, en, ex: fetch_exact_charges(client, ikey, qty, en, ex),
    )
    for ev in sync_out.get("events", []):
        st.toast(ev, icon="🔔")
        if tg_token and tg_chat:
            send_telegram_alert(tg_token, tg_chat, f"🔔 *NIFTY V9.1 Paper Event*\n`{ev}`")

    # Side-by-side Live Header Bar: LEFT = NIFTY Spot Price | RIGHT = Current Month Future VWAP
    t1, t2, t3, t4 = st.columns([1.2, 1.3, 1.1, 1.0])
    t1.metric(
        label="🟢 NIFTY Spot (Live)",
        value=f"{spot_ltp:,.2f}" if spot_ltp > 0 else "Loading...",
        delta=spot_delta_str,
    )
    vwap_delta = (
        f"Fut {fut_ltp:,.1f} ({diff_vwap:+.1f} vs VWAP)"
        if (finite(fut_ltp) and finite(diff_vwap))
        else vwap_info["source"]
    )
    t2.metric(
        label=f"📊 {fut_sym} VWAP (Live)",
        value=f"{fut_vwap:,.2f}" if finite(fut_vwap) else "Fetching...",
        delta=vwap_delta,
    )
    with st.container(border=True):
        render_fut_vwap_mini_chart(
            fut_5m=st.session_state.get("fut_5m"),
            fut_ltp=fut_ltp,
            fut_vwap=fut_vwap,
            spot_ltp=spot_ltp,
            spot_open=float(spot_t.get("cp") or 0.0) if float(spot_t.get("cp") or 0.0) > 0 else None,
            fut_sym=fut_sym,
        )
    t3.metric(
        label="⚡ Live Feed",
        value="WS V3 LIVE" if ws_stat["ticks_received"] > 0 else "AUTO-QUOTE",
        delta=f"Ticks: {ws_stat['ticks_received']} @ {now_ist().strftime('%H:%M:%S')}",
    )
    if sync_out["open_positions"]:
        pos0 = sync_out["open_positions"][0]
        t4.metric(
            label=f"Open: {pos0['contract']}",
            value=f"₹{pos0['live_bid']:.2f}",
            delta=f"P&L ₹{pos0['live_pnl']:+,.0f}",
        )
    else:
        sig_cur = st.session_state.get("signal") or {}
        t4.metric(
            label="Signal Status",
            value=str(sig_cur.get("decision", "READY")),
            delta=f"Score {sig_cur.get('score', 0)}/10",
        )


if live_auto_stream and (consent and client) and hasattr(st, "fragment"):
    @st.fragment(run_every=int(live_tick_sec))
    def live_ticker_fragment():
        render_live_ticker_bar()
    live_ticker_fragment()
else:
    render_live_ticker_bar()

st.divider()

# -------------------- MAIN TABS --------------------
tabs = st.tabs([
    "🎯 Pro Signal Desk",
    "⚡ Live WebSocket V3",
    "⛓️ Option Chain & OI",
    "🔁 Bid/Ask Replay",
    "💾 Paper Ledger & DB",
    "🔑 OAuth & Integration Tests",
    "🧪 Volume/OI & Script Lab",
])

# ==================== TAB 1: PRO SIGNAL DESK ====================
with tabs[0]:
    c_exp_row1, c_exp_row2 = st.columns([2, 1])
    expiry_choice = c_exp_row2.selectbox("Option Expiry", ["Current Expiry (Nearest)", "Next Expiry (2nd)", "Monthly / 3rd Expiry"], index=0)
    st.session_state["selected_expiry_choice"] = expiry_choice

    b_5m, b_15m = st.columns(2)
    fetch_05_btn = b_5m.button(
        "🔄 Fetch 05m Candles + OI & Evaluate 05m",
        disabled=not (consent and client),
        type="primary",
        use_container_width=True,
    )
    fetch_15_btn = b_15m.button(
        "🔄 Fetch 15m Candles + OI & Evaluate 15m",
        disabled=not (consent and client),
        type="primary",
        use_container_width=True,
    )

    def _eval_single_tf(tf_min: int):
        c_5_curr = fetch_combined_candles(client, underlying, interval=5, lookback_days=7)
        c_15_curr = fetch_combined_candles(client, underlying, interval=15, lookback_days=10)
        fut_m = resolve_nearest_nifty_future()
        fut_5m_curr = pd.DataFrame()
        if fut_m:
            try:
                f_enc = quote(fut_m["instrument_key"], safe="")
                raw_f1 = parse_candles(client.get(f"/v3/historical-candle/intraday/{f_enc}/minutes/1"))
                fut_5m_curr = resample_futures_oi(remove_incomplete_candle(raw_f1, 1), target_minutes=5)
            except Exception:
                fut_5m_curr = pd.DataFrame()
        exp_dates, all_contracts = resolve_option_expiries(client, underlying)
        exp_idx = 0 if "Current" in expiry_choice else (1 if "Next" in expiry_choice else 2)
        selected_expiry = exp_dates[min(exp_idx, len(exp_dates) - 1)]
        contracts_curr = [c for c in all_contracts if str(c.get("expiry", "")).startswith(selected_expiry)]
        chain_curr = load_chain(client, underlying, selected_expiry)

        ind_5 = indicators(c_5_curr, futures_df=fut_5m_curr)
        ind_15 = indicators(c_15_curr, futures_df=fut_5m_curr)
        st.session_state["candles"] = ind_5
        st.session_state["candles15"] = ind_15
        st.session_state["fut_5m"] = fut_5m_curr
        st.session_state["fut_meta"] = fut_m
        st.session_state["chain"] = chain_curr
        st.session_state["contracts"] = contracts_curr

        if tf_min == 5:
            r5 = ind_5.iloc[-1]
            b_pts = int(sum([r5.close > r5.ema_21, r5.ema_9 > r5.ema_21, r5.close > r5.vwap, int(r5.st_dir) == 1, r5.macd > r5.macd_signal, 52.0 <= r5.rsi_14 <= 70.0]))
            s_pts = int(sum([r5.close < r5.ema_21, r5.ema_9 < r5.ema_21, r5.close < r5.vwap, int(r5.st_dir) == -1, r5.macd < r5.macd_signal, 30.0 <= r5.rsi_14 <= 48.0]))
            bias_5 = "BULLISH" if (b_pts >= 5 and float(r5.adx_14) >= 20.0) else ("BEARISH" if (s_pts >= 5 and float(r5.adx_14) >= 20.0) else "NEUTRAL / CHOP")
            st.session_state["eval_05m"] = {
                "bias": bias_5,
                "bull_6": b_pts,
                "bear_6": s_pts,
                "adx_14": round(float(r5.adx_14), 1) if finite(r5.adx_14) else np.nan,
                "updated_ist": now_ist().strftime("%H:%M:%S IST"),
            }
        else:
            r15 = ind_15.iloc[-1]
            b_15 = int(sum([r15.close > r15.ema_21, r15.ema_9 > r15.ema_21, int(r15.st_dir) == 1, r15.macd > r15.macd_signal]))
            s_15 = int(sum([r15.close < r15.ema_21, r15.ema_9 < r15.ema_21, int(r15.st_dir) == -1, r15.macd < r15.macd_signal]))
            bias_15 = "BULLISH" if (b_15 >= 3 and float(r15.adx_14) >= 16.0) else ("BEARISH" if (s_15 >= 3 and float(r15.adx_14) >= 16.0) else "NEUTRAL / CHOP")
            st.session_state["eval_15m"] = {
                "bias": bias_15,
                "bull_4": b_15,
                "bear_4": s_15,
                "adx_14": round(float(r15.adx_14), 1) if finite(r15.adx_14) else np.nan,
                "updated_ist": now_ist().strftime("%H:%M:%S IST"),
            }

        run_full_signal_evaluation(
            client, underlying, expiry_choice, require_oi_gate,
            risk_budget, max_spread, tg_token, tg_chat, force_manual=True
        )

    if fetch_05_btn:
        try:
            with st.spinner("Fetching 05m candles + OI & evaluating 05m..."):
                _eval_single_tf(5)
            st.success("05m Candles + OI Evaluated!")
        except Exception as exc:
            st.error(f"05m Fetch/Evaluation failed: {exc}")

    if fetch_15_btn:
        try:
            with st.spinner("Fetching 15m candles + OI & evaluating 15m..."):
                _eval_single_tf(15)
            st.success("15m Candles + OI Evaluated!")
        except Exception as exc:
            st.error(f"15m Fetch/Evaluation failed: {exc}")

    e5 = st.session_state.get("eval_05m")
    e15 = st.session_state.get("eval_15m")
    if e5 or e15:
        tf_s1, tf_s2 = st.columns(2)
        if e5:
            tf_s1.info(
                f"**05m Check:** `{e5['bias']}` | Bull `{e5['bull_6']}/6` · Bear `{e5['bear_6']}/6` · ADX `{e5['adx_14']}` ({e5['updated_ist']})"
            )
        else:
            tf_s1.caption("**05m Check:** Haje fetch nahi hoya")
        if e15:
            tf_s2.info(
                f"**15m Check:** `{e15['bias']}` | Bull `{e15['bull_4']}/4` · Bear `{e15['bear_4']}/4` · ADX `{e15['adx_14']}` ({e15['updated_ist']})"
            )
        else:
            tf_s2.caption("**15m Check:** Haje fetch nahi hoya")

    def render_signal_desk_body():
        if auto_eval_signal and (consent and client) and "candles" in st.session_state:
            try:
                run_full_signal_evaluation(
                    client, underlying, expiry_choice, require_oi_gate,
                    risk_budget, max_spread, tg_token, tg_chat
                )
            except Exception:
                pass

        if "candles" not in st.session_state:
            st.info("Tick the consent checkbox in the sidebar and click **Fetch 5m/15m Candles + Futures OI + Option Chain** to load full MTF & OI analysis.")
            return

        df = st.session_state["candles"]
        last = df.iloc[-1]
        sig = st.session_state.get("signal", {"decision": "NO TRADE", "quality": "NOT CALCULATED", "score": 0, "reasons": []})
        oi_box = sig.get("oi") or {}
        prev_day = st.session_state.get("prev_day")
        orb = compute_orb_levels(df)

        live_spot = float(st.session_state.get("live_spot_ltp") or last.close)
        live_fvwap = st.session_state.get("live_fut_vwap")
        fut_meta = st.session_state.get("fut_meta") or {}

        # Signal Decision Banner
        dec = sig.get("decision", "NO TRADE")
        if dec == "BUY CALL":
            st.success(f"🟢 **{dec}** — {sig.get('quality')} (Score: {sig.get('score')}/10)")
        elif dec == "BUY PUT":
            st.error(f"🔴 **{dec}** — {sig.get('quality')} (Score: {sig.get('score')}/10)")
        else:
            st.warning(f"⏸️ **{dec}** — {sig.get('quality')} (Score: {sig.get('score')}/10)")

        # Auto-Picked Contract & 1-Click Paper Trade Execution
        auto_pick = st.session_state.get("auto_pick")
        locked_meta = st.session_state.get("locked_signal")
        if dec in ("BUY CALL", "BUY PUT") and not auto_pick:
            st.warning(
                f"Signal is **{dec}**, but no contract passed strict Bid/Ask quote, spread (`<={max_spread}%`), "
                f"or 1-lot gross risk (`<=₹{float(risk_budget):.0f}`) checks. Adjust spread/risk in Sidebar if needed."
            )
        if auto_pick:
            within_b = auto_pick.get("within_risk_budget", True)
            lock_tag = f" | 🔒 Locked @ {locked_meta['locked_at_ist']}" if locked_meta else ""
            st.info(
                f"🎯 **BUY {int(auto_pick['strike'])} {auto_pick['option_type']}** — `{auto_pick.get('moneyness_label', 'ATM -> ITM')}` (Δ `{auto_pick.get('delta', 0.5)}`{lock_tag})\n\n"
                f"• **Entry Price:** `₹{auto_pick['entry_reference']}` (Expiry: `{auto_pick.get('expiry')}`)\n"
                f"• **Stop-Loss (SL):** `₹{auto_pick['stop_reference']}` (-`{auto_pick.get('sl_points', 0)}` pts)\n"
                f"• **Target:** `₹{auto_pick['target_reference']}` (+`{auto_pick.get('target_points', 0)}` pts)\n"
                f"• **1 Lot ({auto_pick['lot_size']} Qty):** Risk `₹{auto_pick.get('risk_per_lot_est', auto_pick['total_risk_est']):.0f}` | Reward `₹{auto_pick.get('reward_per_lot_est', 0):.0f}`"
            )
            if locked_meta and st.button("🔓 Unlock Signal Cooldown (Allow Fresh Scan)"):
                st.session_state.pop("locked_signal", None)
                st.session_state.pop("last_evaluated_bar_ts", None)
                st.rerun()
            if not within_b:
                st.warning(f"⚠️ {auto_pick.get('risk_note')} — Increase Max Risk Per Trade in Sidebar (`>>`) to `₹{int(auto_pick.get('risk_per_lot_est', 1000)) + 100}` to log this paper trade.")
            if st.button("⚡ Open Paper Trade from Recommended Strike", type="primary", use_container_width=True):
                try:
                    eff_budget = max(float(risk_budget), float(auto_pick.get("risk_per_lot_est", risk_budget))) if not within_b else float(risk_budget)
                    tid = db.open_paper_trade(
                        expiry=str(auto_pick["expiry"]),
                        option_type=str(auto_pick["option_type"]),
                        strike=float(auto_pick["strike"]),
                        lot_size=int(auto_pick["lot_size"]),
                        entry_price=float(auto_pick["entry_reference"]),
                        stop_price=float(auto_pick["stop_reference"]),
                        target_price=float(auto_pick["target_reference"]),
                        risk_budget=eff_budget,
                        instrument_key=str(auto_pick["instrument_key"]),
                        notes="AUTO_V91_SIGNAL",
                    )
                    st.toast(f"Paper Trade Opened: {tid}", icon="🚀")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        # KPI Row 1: NIFTY Spot (Left) + Current Month Future VWAP (Right) + ATM PCR + 3+3 OI Vote
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("NIFTY Spot", f"{live_spot:,.2f}")
        k2.metric(
            f"{fut_meta.get('trading_symbol', 'Curr Fut')} VWAP",
            f"{live_fvwap:,.2f}" if finite(live_fvwap) else f"{last.vwap:,.2f}",
        )
        k3.metric("ATM PCR (±500)", f"{oi_box['pcr']:.3f}" if finite(oi_box.get("pcr")) else "N/A")
        k4.metric("3+3 OI Vote", str(oi_box.get("vote_bias", "N/A")), f"CE:{oi_box.get('bullish_ce', 0)}/3 | PE:{oi_box.get('bullish_pe', 0)}/3")

        # KPI Row 2
        k5, k6, k7, k8 = st.columns(4)
        k5.metric("ADX 14 / ATR 14", f"{last.adx_14:.1f} / {last.atr_14:.1f}" if finite(last.adx_14) else "N/A")
        k6.metric("Call / Put OI Wall", f"{int(oi_box['call_wall'])} / {int(oi_box['put_wall'])}" if (finite(oi_box.get("call_wall")) and finite(oi_box.get("put_wall"))) else "N/A")
        k7.metric("PDH / PDL", f"{prev_day['pdh']:.0f} / {prev_day['pdl']:.0f}" if prev_day else "N/A")
        k8.metric("15m ORB H/L", f"{orb['orb_high']:.0f} / {orb['orb_low']:.0f}" if orb else "N/A")

        # Pro-Level TradingView Lightweight Chart (Default 15m · 15m/30m/1h/1d · Live Tick-by-Tick + Hand Pan & Zoom)
        tf_col1, tf_col2 = st.columns([1.8, 2.2])
        chart_tf = tf_col1.radio("Chart Timeframe", ["15m", "30m", "1h", "1d"], index=0, horizontal=True, key="pro_tv_tf")
        tf_col2.caption("Live Tick-by-Tick Candles · Hath/finger naal Pan & Zoom karo (auto-reset nahi hovega)")

        def _build_tf_candles(src_5m: pd.DataFrame, src_15m: pd.DataFrame | None, tf_sel: str) -> tuple[pd.DataFrame, int]:
            base_c = (src_15m if (src_15m is not None and not src_15m.empty) else src_5m).copy()
            base_c["timestamp"] = pd.to_datetime(base_c["timestamp"], utc=True, errors="coerce")
            base_c = base_c.dropna(subset=["timestamp"]).sort_values("timestamp")
            rule_map = {"15m": ("15min", 15), "30m": ("30min", 30), "1h": ("60min", 60), "1d": ("1D", 1440)}
            rule, mins = rule_map.get(tf_sel, ("15min", 15))
            if tf_sel == "15m" and src_15m is not None and not src_15m.empty:
                return src_15m.copy(), 15
            g = base_c.set_index("timestamp").resample(rule, label="left", closed="left").agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
            }).dropna(subset=["open", "close"]).reset_index()
            return g, mins

        src_5_main = st.session_state.get("candles")
        if src_5_main is None or src_5_main.empty:
            src_5_main = df
        src_15_main = st.session_state.get("candles15")
        base_df_main, intv_min_main = _build_tf_candles(src_5_main, src_15_main, chart_tf)
        if base_df_main is None or base_df_main.empty:
            base_df_main = df

        ws_latest_main = ws_mgr.get_latest_ticks()
        ws_spot_main = ws_latest_main.get(underlying) or {}
        tick_px_main = float(ws_spot_main.get("ltp") or st.session_state.get("live_spot_ltp") or base_df_main.iloc[-1]["close"])

        if intv_min_main <= 60:
            live_df_main = merge_live_tick_into_candles(base_df_main, tick_px_main, interval_minutes=intv_min_main)
        else:
            live_df_main = base_df_main.copy()
            if finite(tick_px_main) and float(tick_px_main) > 0 and not live_df_main.empty:
                idx_l = len(live_df_main) - 1
                live_df_main.at[idx_l, "high"] = max(float(live_df_main.at[idx_l, "high"]), float(tick_px_main))
                live_df_main.at[idx_l, "low"] = min(float(live_df_main.at[idx_l, "low"]), float(tick_px_main))
                live_df_main.at[idx_l, "close"] = float(tick_px_main)

        ind_main = indicators(live_df_main, futures_df=st.session_state.get("fut_5m")).tail(150).copy().reset_index(drop=True)
        raw_markers = detect_all_candlestick_markers(ind_main)
        clean_markers = []
        last_m_time = -999999999
        for mk in sorted(raw_markers, key=lambda m: int(m.get("time", 0))):
            t_mk = int(mk.get("time", 0))
            step_sec = max(intv_min_main, 5) * 60 * 2
            if t_mk - last_m_time >= step_sec:
                clean_markers.append(mk)
                last_m_time = t_mk

        ts_m = pd.to_datetime(ind_main["timestamp"], utc=True, errors="coerce")
        ind_main["unix_ist"] = (ts_m.astype("int64") // 10**9) + 19800
        ind_main = ind_main.dropna(subset=["unix_ist", "open", "high", "low", "close"]).drop_duplicates("unix_ist", keep="last")

        c_arr, e9_arr, e21_arr, e50_arr, vwap_arr, stb_arr, str_arr = [], [], [], [], [], [], []
        for _, r in ind_main.iterrows():
            t_s = int(r["unix_ist"])
            c_arr.append({
                "time": t_s,
                "open": round(float(r["open"]), 2),
                "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2),
                "close": round(float(r["close"]), 2),
            })
            if "ema_9" in ind_main.columns and finite(r.get("ema_9")):
                e9_arr.append({"time": t_s, "value": round(float(r["ema_9"]), 2)})
            if "ema_21" in ind_main.columns and finite(r.get("ema_21")):
                e21_arr.append({"time": t_s, "value": round(float(r["ema_21"]), 2)})
            if "ema_50" in ind_main.columns and finite(r.get("ema_50")):
                e50_arr.append({"time": t_s, "value": round(float(r["ema_50"]), 2)})
            if "vwap" in ind_main.columns and finite(r.get("vwap")):
                vwap_arr.append({"time": t_s, "value": round(float(r["vwap"]), 2)})
            if "supertrend" in ind_main.columns and finite(r.get("supertrend")):
                pt_st = {"time": t_s, "value": round(float(r["supertrend"]), 2)}
                if int(r.get("st_dir") or 1) == 1:
                    stb_arr.append(pt_st)
                else:
                    str_arr.append(pt_st)

        min_vis_t = int(ind_main["unix_ist"].min()) if not ind_main.empty else 0
        vis_pat_markers = [m for m in clean_markers if int(m.get("time", 0)) >= min_vis_t]

        live_tok_for_js = get_active_token() if (consent and client and live_auto_stream) else ""
        payload_pro = _json_tv.dumps({
            "candles": c_arr,
            "ema9": e9_arr,
            "ema21": e21_arr,
            "ema50": e50_arr,
            "vwap": vwap_arr,
            "st_bull": stb_arr,
            "st_bear": str_arr,
            "markers": vis_pat_markers,
            "tfLabel": chart_tf,
            "intervalSec": int(intv_min_main) * 60,
            "token": live_tok_for_js,
            "underlyingKey": str(underlying).strip(),
        })

        pro_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
          <meta charset="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
          <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
          <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
            html, body {{ width: 100%; height: 470px; background: #ffffff; color: #131722; overflow: hidden; }}
            .pro-shell {{ width: 100%; height: 470px; border: 1px solid #e0e3eb; border-radius: 8px; background: #ffffff; display: flex; flex-direction: column; }}
            .pro-bar {{
              display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
              gap: 6px; padding: 6px 8px; border-bottom: 1px solid #f0f3fa; background: #f8f9fd;
            }}
            .pro-chips {{ display: flex; flex-wrap: wrap; gap: 4px; }}
            .chip {{
              border: 1px solid #d1d4dc; background: #ffffff; color: #131722;
              font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 4px; cursor: pointer;
            }}
            .chip.on {{ background: #2962ff; color: #ffffff; border-color: #2962ff; }}
            .pro-right {{ display: flex; align-items: center; gap: 6px; }}
            .live-pill {{
              font-size: 10px; font-weight: 700; color: #089981;
              background: rgba(8,153,129,0.12); padding: 2px 6px; border-radius: 4px;
            }}
            .reset-btn {{
              border: 1px solid #d1d4dc; background: #ffffff; color: #131722;
              font-size: 10.5px; font-weight: 700; padding: 2px 8px; border-radius: 4px; cursor: pointer;
            }}
            #tv-pro-canvas {{
              flex: 1; width: 100%; position: relative;
              touch-action: none; -webkit-user-select: none; user-select: none;
            }}
          </style>
        </head>
        <body>
          <div class="pro-shell">
            <div class="pro-bar">
              <div class="pro-chips">
                <button class="chip on" id="c-ema" onclick="togglePro('ema')">EMA 9/21/50</button>
                <button class="chip on" id="c-vwap" onclick="togglePro('vwap')">VWAP</button>
                <button class="chip on" id="c-st" onclick="togglePro('st')">Supertrend</button>
                <button class="chip on" id="c-pat" onclick="togglePro('pat')">Patterns</button>
              </div>
              <div class="pro-right">
                <span class="live-pill" id="live-px-badge">LIVE</span>
                <button class="reset-btn" onclick="resetProView()">Fit / Reset</button>
              </div>
            </div>
            <div id="tv-pro-canvas"></div>
          </div>
          <script>
            const PRO_DATA = {payload_pro};
            const host = document.getElementById("tv-pro-canvas");

            const chart = LightweightCharts.createChart(host, {{
              width: host.clientWidth || 360,
              height: host.clientHeight || 425,
              layout: {{
                background: {{ type: "solid", color: "#ffffff" }},
                textColor: "#131722",
                fontSize: 11,
              }},
              grid: {{
                vertLines: {{ color: "#f0f3fa" }},
                horzLines: {{ color: "#f0f3fa" }},
              }},
              crosshair: {{
                mode: LightweightCharts.CrosshairMode.Magnet,
              }},
              rightPriceScale: {{
                borderColor: "#e0e3eb",
                autoScale: true,
              }},
              timeScale: {{
                borderColor: "#e0e3eb",
                timeVisible: true,
                secondsVisible: false,
                rightOffset: 6,
                barSpacing: 8,
                fixLeftEdge: false,
                fixRightEdge: false,
              }},
              kineticScroll: {{
                touch: true,
                mouse: true,
              }},
              handleScroll: {{
                mouseWheel: true,
                pressedMouseMove: true,
                horzTouchDrag: true,
                vertTouchDrag: true,
              }},
              handleScale: {{
                axisPressedMouseMove: {{ time: true, price: true }},
                axisDoubleClickReset: {{ time: true, price: true }},
                mouseWheel: true,
                pinch: true,
              }},
            }});

            const candleSeries = chart.addCandlestickSeries({{
              upColor: "#089981",
              downColor: "#f23645",
              borderVisible: false,
              wickUpColor: "#089981",
              wickDownColor: "#f23645",
            }});
            candleSeries.setData(PRO_DATA.candles);
            candleSeries.setMarkers(PRO_DATA.markers);

            const ema9 = chart.addLineSeries({{ color: "#2962ff", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
            ema9.setData(PRO_DATA.ema9);

            const ema21 = chart.addLineSeries({{ color: "#ff6d00", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
            ema21.setData(PRO_DATA.ema21);

            const ema50 = chart.addLineSeries({{ color: "#9c27b0", lineWidth: 1.3, priceLineVisible: false, lastValueVisible: false }});
            ema50.setData(PRO_DATA.ema50);

            const vwapLine = chart.addLineSeries({{ color: "#e91e63", lineWidth: 2.0, lineStyle: 2, priceLineVisible: false, lastValueVisible: true, title: "VWAP" }});
            vwapLine.setData(PRO_DATA.vwap);

            const stBull = chart.addLineSeries({{ color: "#00c853", lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false }});
            stBull.setData(PRO_DATA.st_bull);

            const stBear = chart.addLineSeries({{ color: "#ff1744", lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false }});
            stBear.setData(PRO_DATA.st_bear);

            const visState = {{ ema: true, vwap: true, st: true, pat: true }};
            function togglePro(k) {{
              visState[k] = !visState[k];
              document.getElementById("c-" + k).classList.toggle("on", visState[k]);
              if (k === "ema") {{
                ema9.applyOptions({{ visible: visState.ema }});
                ema21.applyOptions({{ visible: visState.ema }});
                ema50.applyOptions({{ visible: visState.ema }});
              }} else if (k === "vwap") {{
                vwapLine.applyOptions({{ visible: visState.vwap }});
              }} else if (k === "st") {{
                stBull.applyOptions({{ visible: visState.st }});
                stBear.applyOptions({{ visible: visState.st }});
              }} else if (k === "pat") {{
                candleSeries.setMarkers(visState.pat ? PRO_DATA.markers : []);
              }}
            }}

            function resetProView() {{
              chart.timeScale().fitContent();
            }}

            // Live tick-by-tick candle updater inside the chart (preserves user pan & zoom)
            let workingCandle = PRO_DATA.candles.length ? Object.assign({{}}, PRO_DATA.candles[PRO_DATA.candles.length - 1]) : null;
            const badgeEl = document.getElementById("live-px-badge");

            function applyLiveTick(px) {{
              const val = Number(px);
              if (!isFinite(val) || val <= 0 || !workingCandle) return;
              const nowUnixIst = Math.floor(Date.now() / 1000) + 19800;
              const intv = Number(PRO_DATA.intervalSec || 900);
              const bucket = intv >= 86400 ? Number(workingCandle.time) : (Math.floor(nowUnixIst / intv) * intv);

              if (bucket > Number(workingCandle.time)) {{
                workingCandle = {{
                  time: bucket,
                  open: Number(workingCandle.close),
                  high: Math.max(Number(workingCandle.close), val),
                  low: Math.min(Number(workingCandle.close), val),
                  close: val,
                }};
              }} else {{
                workingCandle.high = Math.max(Number(workingCandle.high), val);
                workingCandle.low = Math.min(Number(workingCandle.low), val);
                workingCandle.close = val;
              }}

              candleSeries.update({{
                time: Number(workingCandle.time),
                open: Number(workingCandle.open),
                high: Number(workingCandle.high),
                low: Number(workingCandle.low),
                close: Number(workingCandle.close),
              }});
              if (badgeEl) {{
                badgeEl.textContent = "LIVE " + val.toFixed(2);
              }}
            }}

            if (workingCandle && badgeEl) {{
              badgeEl.textContent = "LIVE " + Number(workingCandle.close).toFixed(2);
            }}

            // Poll live quote directly every ~1.2s during NSE market hours when token is active
            if (PRO_DATA.token && PRO_DATA.underlyingKey) {{
              const qUrl = "https://api.upstox.com/v2/market-quote/ltp?instrument_key=" + encodeURIComponent(PRO_DATA.underlyingKey);
              setInterval(async () => {{
                try {{
                  const now = new Date();
                  const ist = new Date(now.toLocaleString("en-US", {{ timeZone: "Asia/Kolkata" }}));
                  const wd = ist.getDay();
                  const mins = ist.getHours() * 60 + ist.getMinutes();
                  if (wd < 1 || wd > 5 || mins < (9 * 60 + 15) || mins > (15 * 60 + 30)) return;
                  const r = await fetch(qUrl, {{
                    headers: {{ "Authorization": "Bearer " + PRO_DATA.token, "Accept": "application/json" }}
                  }});
                  if (!r.ok) return;
                  const j = await r.json();
                  const d = j && j.data ? j.data : {{}};
                  for (const k in d) {{
                    if (d[k] && isFinite(Number(d[k].last_price))) {{
                      applyLiveTick(Number(d[k].last_price));
                      break;
                    }}
                  }}
                }} catch (_) {{}}
              }}, 1200);
            }}

            if (typeof ResizeObserver !== "undefined") {{
              const ro = new ResizeObserver(() => {{
                chart.applyOptions({{ width: host.clientWidth, height: host.clientHeight }});
              }});
              ro.observe(host);
            }}
          </script>
        </body>
        </html>
        """
        components.html(pro_html, height=476, scrolling=False)

        with st.expander("🏦 ATM Strike Writer & Buyer Matrix (Put/Call Writers & Buyers)", expanded=True):
            s_dom = sig.get("strike_dominance") or {}
            if s_dom.get("summary"):
                st.write(f"**ATM Conviction:** {s_dom['summary']}")
            dom_tbl = s_dom.get("table")
            if isinstance(dom_tbl, pd.DataFrame) and not dom_tbl.empty:
                st.dataframe(dom_tbl, use_container_width=True, hide_index=True)

        with st.expander("📋 Signal Gate Reasons & 3+3 ATM OI Buildup Breakdown", expanded=False):
            for r in sig.get("reasons", []):
                st.write("• " + str(r))
            six_tbl = oi_box.get("six_table")
            if isinstance(six_tbl, pd.DataFrame) and not six_tbl.empty:
                st.caption(f"OI Comparison Basis: `{oi_box.get('basis')}` | Max Pain: `{oi_box.get('max_pain')}`")
                st.dataframe(six_tbl, use_container_width=True, hide_index=True)

    if auto_eval_signal and (consent and client) and hasattr(st, "fragment"):
        @st.fragment(run_every=45)
        def auto_signal_fragment():
            render_signal_desk_body()
        auto_signal_fragment()
    else:
        render_signal_desk_body()


# ==================== TAB 2: LIVE WEBSOCKET V3 STREAM ====================
with tabs[1]:
    st.subheader("⚡ Upstox Market Data Feed V3 — Real-Time WebSocket Stream")
    st.caption("Streams live ticks for NIFTY Spot, Current Month NIFTY Future, India VIX, and ATM Option Strikes.")

    default_keys = ["NSE_INDEX|Nifty 50", "NSE_INDEX|India VIX"]
    if fut_meta_global:
        default_keys.append(fut_meta_global["instrument_key"])
    if "chain" in st.session_state and not st.session_state["chain"].empty:
        ch = st.session_state["chain"]
        spot_ref = float(ch["underlying_spot_price"].dropna().iloc[0]) if ch["underlying_spot_price"].notna().any() else 25000.0
        near_keys = ch[ch["strike"].sub(spot_ref).abs() <= 150]["instrument_key"].dropna().unique().tolist()[:8]
        default_keys.extend(near_keys)

    ws_keys_text = st.text_area(
        "Instrument Keys to Stream (one per line or comma-separated)",
        value="\n".join(dict.fromkeys(default_keys)),
        height=110,
    )
    auto_archive_ws = st.checkbox("Auto-archive valid Bid/Ask ticks to SQLite database", value=True)

    c_ws1, c_ws2, c_ws3 = st.columns(3)
    if c_ws1.button("▶️ Start / Update Live WebSocket V3", disabled=not (consent and client), type="primary", use_container_width=True):
        try:
            keys_list = [k.strip() for k in ws_keys_text.replace(",", "\n").splitlines() if k.strip()]

            def _archive_cb(tick: dict):
                if auto_archive_ws and tick.get("bid_price", 0) > 0 and tick.get("ask_price", 0) >= tick.get("bid_price", 0):
                    bp, ap = float(tick["bid_price"]), float(tick["ask_price"])
                    sp = round((ap - bp) / ((ap + bp) / 2.0) * 100.0, 3)
                    db.insert_quote_snapshot({
                        "capture_ts_utc": tick.get("received_utc"),
                        "provider_ts_utc": pd.to_datetime(int(tick["ltt_ms"]), unit="ms", utc=True).isoformat() if tick.get("ltt_ms") else tick.get("received_utc"),
                        "instrument_key": tick["instrument_key"],
                        "last_price": tick.get("ltp"),
                        "bid_price": bp,
                        "ask_price": ap,
                        "bid_qty": tick.get("bid_qty"),
                        "ask_qty": tick.get("ask_qty"),
                        "spread_pct": sp,
                        "oi": tick.get("oi"),
                        "delta": tick.get("delta"),
                        "iv": tick.get("iv"),
                        "source": "UPSTOX_WS_V3_LIVE",
                    })

            ws_mgr.start(get_active_token(), keys_list, mode="full", on_tick=_archive_cb)
            st.toast("WebSocket V3 Stream Started!", icon="⚡")
        except Exception as exc:
            st.error(f"WebSocket V3 start failed: {exc}")

    if c_ws2.button("⏹️ Stop WebSocket V3", use_container_width=True):
        ws_mgr.stop()
        st.toast("WebSocket V3 Stopped.")

    if c_ws3.button("🔄 Refresh Live Ticks View", use_container_width=True):
        st.rerun()

    ws_stat = ws_mgr.status_snapshot()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stream Status", ws_stat["status"])
    m2.metric("Ticks Received", ws_stat["ticks_received"])
    m3.metric("Live Instruments", ws_stat["instruments_live"])
    m4.metric("Last Tick UTC", str(ws_stat["last_tick_utc"] or "Waiting")[-15:])
    if ws_stat["last_error"]:
        st.error(f"Stream Message: {ws_stat['last_error']}")

    ticks_now = ws_mgr.get_latest_ticks()
    if ticks_now:
        st.dataframe(pd.DataFrame(list(ticks_now.values())), use_container_width=True, hide_index=True)
    else:
        st.info("WebSocket V3 connects automatically during live session; click Start/Update above to include Option Strike keys.")


# ==================== TAB 3: OPTION CHAIN & OI ANALYTICS ====================
with tabs[2]:
    st.subheader("⛓️ Option Chain, Greeks & Manual Candidate Builder")
    if "chain" not in st.session_state:
        st.info("Fetch Option Chain from Tab 1 first.")
    else:
        chain = st.session_state["chain"]
        spot = float(chain["underlying_spot_price"].dropna().iloc[0]) if chain["underlying_spot_price"].notna().any() else float("nan")
        near = chain[chain["strike"].between(spot - 400, spot + 400)] if np.isfinite(spot) else chain

        ce_c = near[near["option_type"] == "CE"].sort_values("strike")
        pe_c = near[near["option_type"] == "PE"].sort_values("strike")
        oi_fig = go.Figure()
        oi_fig.add_trace(go.Bar(x=ce_c["strike"], y=ce_c["oi"], name="CE OI (Resistance)", marker_color="#ef5350"))
        oi_fig.add_trace(go.Bar(x=pe_c["strike"], y=pe_c["oi"], name="PE OI (Support)", marker_color="#26a69a"))
        if np.isfinite(spot):
            oi_fig.add_vline(x=spot, line_dash="dash", line_color="orange", annotation_text="Spot")
        oi_fig.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=25, b=10))
        st.plotly_chart(oi_fig, use_container_width=True)

        st.dataframe(near.sort_values(["strike", "option_type"]), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download Option Chain CSV", chain.to_csv(index=False), "option_chain_v91.csv", "text/csv")


# ==================== TAB 4: BID/ASK REPLAY & WALK-FORWARD ====================
with tabs[3]:
    st.subheader("🔁 Historical Option Bid/Ask Snapshot Replay & Contract Matching")
    st.caption("Replays option signals against recorded Bid/Ask depth snapshots (from SQLite DB or uploaded CSV) with contract matching, staleness guard, and MAE/MFE.")

    use_db_quotes = st.checkbox("Use recorded Bid/Ask snapshots from persistent SQLite database", value=True)
    up_quotes = st.file_uploader("Or upload Quote Snapshots CSV", type=["csv"], key="rep_q")
    up_signals = st.file_uploader("Upload Signal Schedule CSV (entry_time_utc, exit_time_utc, instrument_key or expiry/strike/option_type, quantity)", type=["csv"], key="rep_s")

    r_c1, r_c2, r_c3 = st.columns(3)
    max_stale = r_c1.number_input("Max Quote Staleness (sec)", min_value=1.0, max_value=300.0, value=15.0, step=1.0)
    rt_charges = r_c2.number_input("Round-trip Charges (₹)", min_value=0.0, value=45.0, step=5.0)
    slip_unit = r_c3.number_input("Slippage per unit/side (₹)", min_value=0.0, value=0.05, step=0.01)

    if st.button("▶️ Run Bid/Ask Contract Replay", type="primary"):
        try:
            q_source = db.load_quote_snapshots() if use_db_quotes else (pd.read_csv(up_quotes) if up_quotes else pd.DataFrame())
            s_source = pd.read_csv(up_signals) if up_signals else pd.DataFrame()
            if q_source.empty or s_source.empty:
                st.warning("Both Quote Snapshots (in DB or CSV) and a Signal Schedule CSV are required.")
            else:
                contracts_df = pd.DataFrame(st.session_state.get("contracts", []))
                rep_df, rep_sum = replay_bid_ask_trades(
                    q_source,
                    s_source,
                    contracts_df=contracts_df,
                    max_stale_sec=max_stale,
                    max_entry_spread_pct=max_spread,
                    round_trip_charges_inr=rt_charges,
                    slippage_per_unit_per_side=slip_unit,
                )
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Matched Trades", rep_sum["matched_trades"])
                s2.metric("Rejected Signals", rep_sum["rejected_signals"])
                s3.metric("Win Rate (%)", f"{rep_sum['win_rate_pct']}%")
                s4.metric("Net Replay P&L", f"₹{rep_sum['total_net_pnl']:+,.2f}")
                if not rep_df.empty:
                    st.dataframe(rep_df, use_container_width=True, hide_index=True)
                    st.download_button("⬇️ Download Replay Results CSV", rep_df.to_csv(index=False), "bid_ask_replay_v91.csv", "text/csv")
                if rep_sum["rejections"]:
                    with st.expander("Rejected Signal Diagnostics"):
                        st.json(rep_sum["rejections"])
        except Exception as exc:
            st.error(f"Replay error: {exc}")

    st.divider()
    st.markdown("#### Walk-Forward Out-of-Sample Report")
    wf_src = st.radio("Walk-Forward Data Source", ["SQLite Closed Paper Trades", "Upload Trade Results CSV"], horizontal=True)
    wf_up = st.file_uploader("Upload Trade Results CSV (entry_time_utc, net_pnl)", type=["csv"], key="wf_csv") if wf_src == "Upload Trade Results CSV" else None
    if st.button("Build Walk-Forward Report"):
        try:
            if wf_src == "SQLite Closed Paper Trades":
                pt = db.load_paper_trades()
                closed_pt = pt[pt["status"] == "CLOSED"].copy()
                if not closed_pt.empty:
                    closed_pt["entry_time_utc"] = pd.to_datetime(closed_pt["entry_time_ist"], errors="coerce", utc=True)
                wf_df = walk_forward_report(closed_pt)
            else:
                wf_df = walk_forward_report(pd.read_csv(wf_up)) if wf_up else pd.DataFrame()
            if wf_df.empty:
                st.warning("Insufficient date span for 60-day train + 20-day test walk-forward windows yet.")
            else:
                st.dataframe(wf_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(str(exc))


# ==================== TAB 5: PAPER LEDGER & DB RECOVERY ====================
with tabs[4]:
    st.subheader("📊 Multi-Week Live Paper Validation Scorecard")
    sc = db.validation_scorecard()
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Clean Sessions", f"{sc['clean_sessions']} / {sc['target_sessions']}")
    v2.metric("Closed Paper Trades", f"{sc['closed_paper_trades']} / {sc['target_trades']}")
    v3.metric("Win Rate / PF", f"{sc['win_rate_pct']}% / {sc['profit_factor']}")
    v4.metric("Readiness Status", sc["live_readiness"])

    st.divider()
    st.subheader("📝 Persistent Paper Trade Ledger (SQLite WAL)")
    ledger = db.load_paper_trades()
    if not ledger.empty:
        open_tr = ledger[ledger["status"] == "OPEN"]
        if not open_tr.empty:
            c1, c2, c3 = st.columns([2, 1, 1])
            tid_close = c1.selectbox("Select Open Trade", open_tr["trade_id"].tolist())
            exit_px = c2.number_input("Exit Bid Price (₹)", min_value=0.05, value=105.0, step=0.5)
            if c3.button("✅ Close Trade"):
                row_t = open_tr[open_tr["trade_id"] == tid_close].iloc[0]
                ch = fetch_exact_charges(client, str(row_t["instrument_key"]), int(row_t["quantity"]), float(row_t["entry_price"]), float(exit_px))
                res_c = db.close_paper_trade(tid_close, float(exit_px), charges=ch, reason="MANUAL_EXIT")
                st.toast(f"Closed {tid_close}: Net ₹{res_c['net_pnl']:+,.2f}")
                st.rerun()
        st.dataframe(ledger, use_container_width=True, hide_index=True)
    else:
        st.info("No paper trades recorded yet.")

    st.divider()
    st.subheader("🗓️ Daily Paper Session Evidence Log")
    s_c1, s_c2 = st.columns(2)
    s_date = s_c1.date_input("Session Date", value=date.today())
    s_ver = s_c2.checkbox("Verified against NSE F&O session calendar", value=True)
    s_dq = st.checkbox("Data quality checks passed", value=True)
    n1, n2, n3 = st.columns(3)
    sig_cnt = n1.number_input("Signals Observed", min_value=0, value=0, step=1)
    tr_cnt = n2.number_input("Paper Trades", min_value=0, value=0, step=1)
    rej_cnt = n3.number_input("Rejected / NO TRADE", min_value=0, value=0, step=1)
    s_note = st.text_input("Session Notes")
    if st.button("Save Session Evidence to SQLite"):
        db.save_session_log(str(s_date), s_ver, s_dq, sig_cnt, tr_cnt, rej_cnt, s_note)
        st.success("Session log saved persistently!")
        st.rerun()

    st.divider()
    st.subheader("🛡️ Database Health, Backup & Disaster Recovery")
    st.json(db.health_check())
    b1, b2 = st.columns(2)
    b1.download_button(
        "⬇️ Download Full SQLite Backup (.zip)",
        data=db.export_full_backup_zip(),
        file_name=f"nifty_v91_backup_{datetime.now(IST).strftime('%Y%m%d_%H%M')}.zip",
        mime="application/zip",
        use_container_width=True,
    )
    restore_csv = b2.file_uploader("Restore Paper Trades from CSV Backup", type=["csv"], key="restore_pt")
    if restore_csv is not None:
        cnt = db.restore_paper_trades_csv(pd.read_csv(restore_csv))
        st.success(f"Restored {cnt} paper trades into SQLite database!")


# ==================== TAB 6: OAUTH 2.0 & INTEGRATION TESTS ====================
with tabs[5]:
    st.subheader("🔑 Upstox OAuth 2.0 Login & Token Management")
    st.caption("Configure UPSTOX_API_KEY, UPSTOX_API_SECRET, and UPSTOX_REDIRECT_URI in Streamlit Secrets (or enter below) for 1-click OAuth login.")

    oa1, oa2, oa3 = st.columns(3)
    api_key_in = oa1.text_input("Upstox API Key (client_id)", value=_secret("UPSTOX_API_KEY"), key="oauth_api_key")
    api_sec_in = oa2.text_input("Upstox API Secret", value=_secret("UPSTOX_API_SECRET"), type="password", key="oauth_api_secret")
    redir_in = oa3.text_input("Redirect URI (this Streamlit app URL)", value=_secret("UPSTOX_REDIRECT_URI"), key="oauth_redirect_uri")

    if api_key_in and redir_in:
        login_url, st_val = build_oauth_login_url(api_key_in, redir_in, state=st.session_state.get("oauth_expected_state"))
        st.session_state["oauth_expected_state"] = st_val
        st.link_button("🔗 Login with Upstox OAuth 2.0", login_url, type="primary")

    st.divider()
    st.subheader("🧪 Live Upstox Account Read-Only Integration Test Suite (8 Checks)")
    st.caption("Runs 8 real read-only verification checks against your Upstox account (Profile, Market Status, V3 Candles, Option Contract, Option Chain + OI Confirmation, Market Quote Schema, Brokerage API, and WebSocket V3 Handshake).")

    if st.button("🚀 Run 8-Point Live Upstox Integration Tests", disabled=not (consent and client), type="primary"):
        with st.spinner("Running 8 live read-only integration checks against Upstox..."):
            it_df = run_upstox_integration_suite(get_active_token(), underlying_key=underlying)
            st.session_state["integration_results"] = it_df

    if "integration_results" in st.session_state:
        res_df = st.session_state["integration_results"]
        passed = int((res_df["Status"] == "PASS").sum())
        st.metric("Integration Checks Passed", f"{passed} / {len(res_df)}")
        st.dataframe(res_df, use_container_width=True, hide_index=True)

# ==================== TAB 7: VOLUME/OI & PINE-STYLE SCRIPT LAB ====================
with tabs[6]:
    st.subheader("🧪 Volume Breakout, Put/Call OI Alignment & Script Lab")
    st.caption("Evaluate volume breakouts above resistance / below support, supportive Put/Call OI writing or unwinding without contradictory activity, and custom script rules.")

    if not allow_after_loss_limit:
        st.info("Accuracy-testing loss-limit override is OFF; strict risk budget per trade remains active.")
    else:
        st.success("Accuracy-testing mode ON: Paper trades can continue for sample/accuracy evaluation.")

    st.markdown("#### 1. Volume Breakout & Support/Resistance Check")
    v_c1, v_c2, v_c3 = st.columns(3)
    res_lvl = v_c1.number_input("Resistance Level", min_value=0.0, value=0.0, step=5.0, key="lab_res")
    sup_lvl = v_c2.number_input("Support Level", min_value=0.0, value=0.0, step=5.0, key="lab_sup")
    vol_mult = v_c3.number_input("Volume Spike Multiplier (vs Avg)", min_value=1.0, max_value=10.0, value=1.5, step=0.1, key="lab_vmult")

    st.markdown("#### 2. Supportive OI & Contradictory Activity Check")
    oi_c1, oi_c2 = st.columns(2)
    put_sup_mode = oi_c1.selectbox(
        "Bullish / Put-Side OI Condition",
        ["Supportive Put Writing (No Contradictory CE Activity)", "Put Unwinding (No Contradictory CE Activity)", "None / Neutral"],
        index=0,
        key="lab_put_oi",
    )
    call_res_mode = oi_c2.selectbox(
        "Bearish / Call-Side OI Condition",
        ["Supportive Call Writing (No Contradictory PE Activity)", "Call Unwinding (No Contradictory PE Activity)", "None / Neutral"],
        index=0,
        key="lab_call_oi",
    )

    st.markdown("#### 3. Pine-Style Strategy Script & Multi-Condition Alert Rules")
    default_script = """# Pine-style rule block (evaluated on latest loaded candles & chain)
ema_fast = EMA(close, 9)
ema_slow = EMA(close, 21)
rsi = RSI(close, 14)
vol_spike = volume > avg_volume * 1.5

BUY_COND = (ema_fast > ema_slow) and (rsi > 55) and vol_spike
SELL_COND = (ema_fast < ema_slow) and (rsi < 45) and vol_spike"""
    script_txt = st.text_area("Strategy Rules (Pine-style notation)", value=default_script, height=160, key="lab_pine_script")

    if st.button("▶️ Run Volume / OI / Script Check", type="primary", use_container_width=True):
        c_src = st.session_state.get("candles15") if ("candles15" in st.session_state and st.session_state["candles15"] is not None and not st.session_state["candles15"].empty) else st.session_state.get("candles")
        if c_src is None or c_src.empty:
            st.warning("Pehlan Pro Signal Desk ton candles fetch karo taa jo live/recent candle te volume check ho sake.")
        else:
            ind_c = indicators(c_src)
            last_r = ind_c.iloc[-1]
            avg_vol = float(pd.to_numeric(ind_c["volume"], errors="coerce").tail(20).mean()) if "volume" in ind_c.columns else 0.0
            cur_vol = float(last_r["volume"]) if ("volume" in last_r and finite(last_r["volume"])) else 0.0
            cur_cl = float(last_r["close"])
            vol_ok = (avg_vol > 0 and cur_vol >= avg_vol * float(vol_mult))

            bull_brk = (res_lvl > 0 and cur_cl > res_lvl and vol_ok)
            bear_brk = (sup_lvl > 0 and cur_cl < sup_lvl and vol_ok)

            st.write(f"• **Candle Close:** `{cur_cl:,.2f}` | **Volume:** `{cur_vol:,.0f}` vs 20-bar Avg `{avg_vol:,.0f}` (Spike `{vol_mult}x`: `{'PASS' if vol_ok else 'NO'}`)")
            if res_lvl > 0:
                st.write(f"• **Bullish Close Above Resistance (`{res_lvl:,.2f}`) + Volume:** `{'CONFIRMED' if bull_brk else 'NOT CONFIRMED'}`")
            if sup_lvl > 0:
                st.write(f"• **Bearish Close Below Support (`{sup_lvl:,.2f}`) + Volume:** `{'CONFIRMED' if bear_brk else 'NOT CONFIRMED'}`")

            ch_df = st.session_state.get("chain")
            if ch_df is not None and not ch_df.empty and "oi_change" in ch_df.columns:
                ce_chg = float(pd.to_numeric(ch_df.loc[ch_df["option_type"] == "CE", "oi_change"], errors="coerce").fillna(0).sum())
                pe_chg = float(pd.to_numeric(ch_df.loc[ch_df["option_type"] == "PE", "oi_change"], errors="coerce").fillna(0).sum())
                st.write(f"• **Chain OI Change Sum:** `CE Chg = {ce_chg:,.0f}` | `PE Chg = {pe_chg:,.0f}`")
                if "Put Writing" in put_sup_mode:
                    put_ok = (pe_chg > 0 and ce_chg <= 0)
                    st.write(f"• **Put Writing Check (No Contradictory CE):** `{'ALIGNED' if put_ok else 'NOT ALIGNED'}`")
                elif "Put Unwinding" in put_sup_mode:
                    put_ok = (pe_chg < 0 and ce_chg <= 0)
                    st.write(f"• **Put Unwinding Check (No Contradictory CE):** `{'ALIGNED' if put_ok else 'NOT ALIGNED'}`")
                if "Call Writing" in call_res_mode:
                    call_ok = (ce_chg > 0 and pe_chg <= 0)
                    st.write(f"• **Call Writing Check (No Contradictory PE):** `{'ALIGNED' if call_ok else 'NOT ALIGNED'}`")
                elif "Call Unwinding" in call_res_mode:
                    call_ok = (ce_chg < 0 and pe_chg <= 0)
                    st.write(f"• **Call Unwinding Check (No Contradictory PE):** `{'ALIGNED' if call_ok else 'NOT ALIGNED'}`")
            else:
                st.caption("Option chain OI change check layi pehlan Pro Signal Desk ton chain fetch karo.")

            st.caption("Script rules noted for research reference (Pine Script syntax is translated to Python/chain checks; direct Pine v5 execution runs inside TradingView).")


st.caption(f"V{APP_VERSION} • Auto-Live Spot & Future VWAP • {now_ist().strftime('%d-%b-%Y %H:%M:%S IST')}")
