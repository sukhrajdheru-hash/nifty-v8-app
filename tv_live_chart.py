"""
tv_live_chart.py — Upstox / TradingView Lightweight Charts Live Component for Streamlit.
Renders an authentic TradingView-style interactive chart matching Upstox's layout:
- Header: Nifty 50 · Timeframe · NSE + Live Price + Net Change (%) + Live Pulse Dot
- Right Y-Axis: Live Price Badge + Real-Time Candle Countdown Timer (MM:SS)
- Unified Multi-Indicator Overlay (all on one chart with interactive pill toggles):
  * Candlesticks (#089981 green / #f23645 red)
  * EMA 9, EMA 21, EMA 50
  * Futures-Anchored VWAP
  * Supertrend (10, 3)
  * Bollinger Bands (20, 2)
  * Key Price Lines: PDH, PDL, 15m ORB High/Low, Call OI Wall, Put OI Wall
- Candlestick Pattern Markers directly on candles:
  * BULL ENGULF, HAMMER, MORNING STAR, PIERCING, IB BULL
  * BEAR ENGULF, SHOOT STAR, EVENING STAR, DARK CLOUD, IB BEAR
"""
from __future__ import annotations

import json
from typing import Optional
import numpy as np
import pandas as pd
try:
    import streamlit.components.v1 as components
except ImportError:
    components = None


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
