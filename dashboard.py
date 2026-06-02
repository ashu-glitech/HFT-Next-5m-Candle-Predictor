import streamlit as st
import pandas as pd
import streamlit.components.v1 as components
import json
import os
import re
import time
from datetime import datetime, timezone

st.set_page_config(
    page_title="WINDFLUX | Institutional Terminal",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── 1. PREMIUM CSS ─────────────────────────────────────────────
st.markdown("""
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
    /* ── BASE ── */
    .stApp { background: #0b0e17; color: #e2e8f0; font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    div.block-container { padding-top: 1.5rem !important; padding-bottom: 0 !important; }
    section[data-testid="stSidebar"] { display: none; }

    /* ── HEADER ── */
    .wf-header {
        display: flex; align-items: center; justify-content: space-between;
        padding: 0.6rem 0; margin-bottom: 0.5rem;
        border-bottom: 1px solid rgba(148,163,184,0.08);
    }
    .wf-logo {
        font-family: 'Outfit', sans-serif; font-size: 1.4rem; font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(120deg, #60a5fa, #a78bfa, #34d399);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .wf-badge {
        font-family: 'JetBrains Mono', monospace; font-size: 0.65rem;
        padding: 3px 10px; border-radius: 20px; font-weight: 700;
        letter-spacing: 0.08em;
    }
    .badge-live { background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(52,211,153,0.3); }
    .badge-session { background: rgba(99,102,241,0.12); color: #a78bfa; border: 1px solid rgba(167,139,250,0.25); }
    .badge-engine { background: rgba(59,130,246,0.12); color: #60a5fa; border: 1px solid rgba(96,165,250,0.25); }
    .wf-badges { display: flex; gap: 6px; align-items: center; }
    .wf-clock {
        font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;
        color: #64748b; letter-spacing: 0.05em;
    }

    /* ── CONTROLS ROW ── */
    .ctrl-bar { padding: 0.5rem 0 0.8rem 0; }
    div[data-baseweb="select"] > div {
        background: rgba(15,22,41,0.9) !important;
        border: 1px solid rgba(148,163,184,0.15) !important;
        color: #f1f5f9 !important; border-radius: 8px !important;
        font-family: 'JetBrains Mono', monospace !important; font-size: 0.82rem !important;
    }
    div[role="radiogroup"] label {
        background: rgba(15,22,41,0.7);
        border: 1px solid rgba(148,163,184,0.1);
        border-radius: 6px !important; color: #94a3b8 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.75rem !important; font-weight: 700 !important;
        padding: 3px 10px !important; transition: all 0.2s;
    }
    div[role="radiogroup"] label[data-checked="true"],
    div[role="radiogroup"] label:has(input:checked) {
        background: rgba(96,165,250,0.15) !important;
        border-color: rgba(96,165,250,0.4) !important;
        color: #60a5fa !important;
    }
    label[data-testid="stWidgetLabel"] p {
        color: #475569 !important; font-size: 0.65rem !important;
        font-weight: 700 !important; text-transform: uppercase; letter-spacing: 0.1em;
    }

    /* ── METRIC CARDS ── */
    .mcard {
        background: linear-gradient(135deg, rgba(15,22,41,0.95), rgba(10,16,30,0.95));
        border: 1px solid rgba(148,163,184,0.08);
        border-radius: 10px; padding: 1rem 1.1rem;
        position: relative; overflow: hidden;
        transition: border-color 0.3s;
    }
    .mcard::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0;
        height: 2px; background: var(--accent, rgba(148,163,184,0.2));
        border-radius: 10px 10px 0 0;
    }
    .mcard-lbl {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.6rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.12em;
        color: #475569; margin-bottom: 6px;
    }
    .mcard-val {
        font-family: 'Outfit', sans-serif;
        font-size: 1.55rem; font-weight: 700;
        color: #f1f5f9; line-height: 1; letter-spacing: -0.02em;
    }
    .mcard-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.6rem; color: #334155;
        margin-top: 5px; font-weight: 500;
    }
    .accent-green { --accent: linear-gradient(90deg,#10b981,#34d399); }
    .accent-red   { --accent: linear-gradient(90deg,#ef4444,#f87171); }
    .accent-blue  { --accent: linear-gradient(90deg,#3b82f6,#60a5fa); }
    .accent-purple{ --accent: linear-gradient(90deg,#8b5cf6,#a78bfa); }
    .accent-amber { --accent: linear-gradient(90deg,#f59e0b,#fbbf24); }
    .accent-teal  { --accent: linear-gradient(90deg,#14b8a6,#34d399); }
    .val-bull { color: #34d399 !important; }
    .val-bear { color: #f87171 !important; }
    .val-neut { color: #94a3b8 !important; }

    /* ── PROB BAR ── */
    .prob-track {
        width: 100%; height: 3px; background: rgba(30,41,59,0.8);
        border-radius: 10px; margin-top: 8px; overflow: hidden;
    }
    .prob-fill { height: 100%; border-radius: 10px; transition: width 0.8s ease; }

    /* ── CHART WRAPPER ── */
    .chart-wrap {
        border: 1px solid rgba(148,163,184,0.08);
        border-radius: 12px; overflow: hidden;
        background: #0d111d;
        box-shadow: 0 4px 40px rgba(0,0,0,0.6), inset 0 1px 0 rgba(255,255,255,0.03);
    }

    /* ── STRATEGY LOG ── */
    .slog {
        background: linear-gradient(135deg, rgba(10,16,30,0.95), rgba(15,22,41,0.9));
        border: 1px solid rgba(148,163,184,0.08);
        border-left: 3px solid var(--lclr, #3b82f6);
        border-radius: 10px; padding: 1.2rem 1.4rem; margin-top: 0.8rem;
    }
    .slog-title {
        font-family: 'Outfit', sans-serif;
        font-size: 0.7rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.15em;
        color: var(--lclr, #3b82f6); margin-bottom: 10px;
        display: flex; align-items: center; gap: 8px;
    }
    .slog-text {
        font-family: 'Inter', sans-serif;
        font-size: 0.82rem; color: #64748b;
        line-height: 1.7;
    }
    </style>
""", unsafe_allow_html=True)

DATA_FILE = "forex_tiingo_realtime.csv"

# ── 2. DATA LOADERS ─────────────────────────────────────────────
def load_json(symbol, tf):
    f = f"candles_{symbol}_{tf}.json"
    if os.path.exists(f):
        try:
            with open(f) as fh:
                return json.load(fh)
        except:
            pass
    return []

def load_preds(symbol, tf):
    try:
        df = pd.read_csv(DATA_FILE)
        return df[(df['timeframe'] == tf) & (df['symbol'] == symbol)].copy()
    except:
        return pd.DataFrame()

# ── 3. HEADER ───────────────────────────────────────────────────
now_str = datetime.now(timezone.utc).strftime("%d %b %Y  %H:%M:%S UTC")
st.markdown(f"""
<div class="wf-header">
    <div class="wf-logo">WINDFLUX</div>
    <div class="wf-badges">
        <span class="wf-badge badge-live">● LIVE</span>
        <span class="wf-badge badge-session">ASIA SESSION</span>
        <span class="wf-badge badge-engine">V2 TRANSFORMER</span>
    </div>
    <div class="wf-clock">{now_str}</div>
</div>
""", unsafe_allow_html=True)

# ── 4. CONTROLS ─────────────────────────────────────────────────
c1, c2 = st.columns([1, 3])
with c1:
    SYMBOL = st.selectbox("Instrument", ["eurusd", "usdjpy", "gbpusd", "audjpy", "usdcad", "eurgbp"])
with c2:
    t_frame = st.radio("Timeframe", ["3min", "5min", "10min", "1hour", "1day"], horizontal=True)

# ── 5. LIVE DATA ─────────────────────────────────────────────────
is_pred_tf = t_frame in ["3min", "5min", "10min"]
candles     = load_json(SYMBOL, t_frame)
df_preds    = load_preds(SYMBOL, t_frame) if is_pred_tf else pd.DataFrame()

neural_data = {"predicted_pips": 0.0, "status": "OFFLINE", "timestamp": "--:--:--", "price": 0.0}
if os.path.exists("neural_pulse_latest.json"):
    try:
        with open("neural_pulse_latest.json") as nf:
            neural_data = json.load(nf)
    except:
        pass

n_pips   = neural_data.get("predicted_pips", 0.0)
n_color  = "#34d399" if n_pips > 0.0 else "#f87171" if n_pips < 0.0 else "#94a3b8"
n_status = neural_data.get("status", "AWAITING TICK...")

# ── 6. METRIC CARDS ─────────────────────────────────────────────
price  = candles[-1]['close']  if candles else 0.0
p_open = candles[-1]['open']   if candles else 0.0
p_high = candles[-1]['high']   if candles else 0.0
p_low  = candles[-1]['low']    if candles else 0.0
chg    = ((price - p_open) / p_open * 100) if p_open else 0.0
chg_cl = "val-bull" if chg >= 0 else "val-bear"

p_dir = "—"; conf = 50
if not df_preds.empty:
    p_dir = str(df_preds.iloc[-1]['predicted_dir']).upper()
    m = re.search(r'PROBABILITY: (Bullish|Bearish) (\d+)%', str(df_preds.iloc[-1]['ai_reply']))
    conf = int(m.group(2)) if m else 50

mtf_str = "—"
if not df_preds.empty:
    mm = re.search(r'MTF_SPIKE: (\[.*?\])', str(df_preds.iloc[-1]['ai_reply']))
    mtf_str = mm.group(1) if mm else "—"

pulse_lbl   = "val-bull" if n_pips > 0 else "val-bear" if n_pips < 0 else "val-neut"
pulse_accent = "accent-green" if n_pips > 0 else "accent-red" if n_pips < 0 else ""
dir_accent   = "accent-green" if p_dir=="UP" else "accent-red" if p_dir=="DOWN" else ""
dir_cls      = "val-bull" if p_dir=="UP" else "val-bear" if p_dir=="DOWN" else "val-neut"

m1,m2,m3,m4,m5,m6 = st.columns(6)

with m1:
    st.markdown(f"""
    <div class="mcard accent-blue">
      <div class="mcard-lbl">Instrument</div>
      <div class="mcard-val" style="font-size:1.3rem;">{SYMBOL.upper()}</div>
      <div class="mcard-sub">{t_frame.upper()} RESOLUTION</div>
    </div>""", unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="mcard {chg_cl.replace('val-','accent-').replace('bull','green').replace('bear','red')}">
      <div class="mcard-lbl">Last Price</div>
      <div class="mcard-val">{price:.5f}</div>
      <div class="mcard-sub {chg_cl}">H {p_high:.5f} &nbsp; L {p_low:.5f}</div>
    </div>""", unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="mcard accent-amber">
      <div class="mcard-lbl">Session Change</div>
      <div class="mcard-val {chg_cl}">{chg:+.3f}%</div>
      <div class="mcard-sub">O {p_open:.5f}</div>
    </div>""", unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="mcard {dir_accent}">
      <div class="mcard-lbl">Fractal Signal</div>
      <div class="mcard-val {dir_cls}" style="font-size:1.3rem;">{p_dir if p_dir != 'NONE' else '—'}</div>
      <div class="prob-track"><div class="prob-fill" style="width:{conf}%;background:{'#34d399' if p_dir=='UP' else '#f87171'};"></div></div>
    </div>""", unsafe_allow_html=True)

with m5:
    st.markdown(f"""
    <div class="mcard {pulse_accent}" style="border-color:rgba(96,165,250,0.15);">
      <div class="mcard-lbl">🧠 Neural Pulse</div>
      <div class="mcard-val {pulse_lbl}">{n_pips:+.2f}</div>
      <div class="mcard-sub">PIPS · {n_status[:18]}</div>
    </div>""", unsafe_allow_html=True)

with m6:
    st.markdown(f"""
    <div class="mcard accent-teal">
      <div class="mcard-lbl">Live Sync</div>
      <div class="mcard-val val-bull" style="font-size:1rem;">ACTIVE ●</div>
      <div class="mcard-sub">LATENCY &lt;50MS</div>
    </div>""", unsafe_allow_html=True)

# ── 7. BUILD CHART DATA ──────────────────────────────────────────
candle_objects = []
for c in (candles or []):
    try:
        dt = pd.to_datetime(c['time'])
        candle_objects.append({
            "time": int(dt.timestamp()),
            "open": c['open'], "high": c['high'], "low": c['low'], "close": c['close']
        })
    except:
        pass

unique_candles = {c['time']: c for c in candle_objects}
cleaned_candles = [unique_candles[t] for t in sorted(unique_candles.keys())]
candles_js = json.dumps(cleaned_candles)

# Ghost prediction candles
ghost_candles_js = "[]"
ghost_color = "#3b82f6"
if cleaned_candles and not df_preds.empty:
    is_up = p_dir == "UP"
    pip   = 0.0003 if is_up else -0.0003
    t_add = int(t_frame.replace('min','')) if 'min' in t_frame else 60
    l_ts  = cleaned_candles[-1]['time']
    o1    = cleaned_candles[-1]['close']
    c1    = o1 + pip; o2 = c1; c2 = c1 + pip
    ghost_candles_js = json.dumps([
        {"time": l_ts+t_add*60,   "open":o1,"high":o1+abs(pip),"low":o1-abs(pip),"close":c1},
        {"time": l_ts+t_add*120,  "open":o2,"high":o2+abs(pip),"low":o2-abs(pip),"close":c2}
    ])
    ghost_color = "#34d399" if is_up else "#f87171"

symbol_upper = SYMBOL.upper()

# ── 8. PREMIUM CHART HTML ───────────────────────────────────────
chart_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:#0d111d; overflow:hidden; font-family:'Inter',system-ui,sans-serif; }}
  #chart {{ width:100%; height:560px; position:relative; }}

  /* ─ TOOLBAR ─ */
  #toolbar {{
    display:flex; align-items:center; gap:10px;
    padding:10px 16px;
    background:rgba(13,17,29,0.98);
    border-bottom:1px solid rgba(148,163,184,0.07);
  }}
  .tb-sym {{
    font-family:'Inter',sans-serif; font-weight:700; font-size:15px; color:#f1f5f9;
    letter-spacing:-0.02em;
  }}
  .tb-price {{
    font-family:'JetBrains Mono',monospace; font-weight:700; font-size:15px;
  }}
  .tb-chg {{
    font-family:'JetBrains Mono',monospace; font-size:11px; font-weight:600;
    padding:2px 8px; border-radius:4px;
  }}
  .up  {{ color:#34d399; }} .down {{ color:#f87171; }}
  .bg-up   {{ background:rgba(52,211,153,0.12); }}
  .bg-down {{ background:rgba(248,113,113,0.12); }}
  .tb-sep {{ width:1px; height:18px; background:rgba(148,163,184,0.1); margin:0 4px; }}
  .tb-tf {{
    font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700;
    padding:2px 9px; border-radius:4px;
    background:rgba(96,165,250,0.12); color:#60a5fa;
    border:1px solid rgba(96,165,250,0.2);
  }}
  .tb-ohlc {{
    font-family:'JetBrains Mono',monospace; font-size:10px; color:#64748b;
    margin-left:auto; display:flex; gap:12px;
  }}
  .ohlc-lbl {{ color:#334155; }}
  .o-val {{ color:#94a3b8; }} .h-val {{ color:#34d399; }} .l-val {{ color:#f87171; }}

  /* ─ TIMER BADGE ─ */
  #timer-badge {{
    position:absolute; right:16px; bottom:16px; z-index:20;
    background:rgba(13,17,29,0.92);
    border:1px solid rgba(52,211,153,0.35);
    color:#34d399;
    padding:5px 14px; border-radius:6px;
    font-family:'JetBrains Mono',monospace; font-weight:700; font-size:12px;
    box-shadow:0 0 20px rgba(52,211,153,0.15);
    letter-spacing:0.05em;
  }}

  /* ─ CROSSHAIR TOOLTIP ─ */
  #ohlc-tooltip {{
    position:absolute; left:16px; top:16px; z-index:20;
    background:rgba(13,17,29,0.92);
    border:1px solid rgba(148,163,184,0.1);
    border-radius:8px; padding:10px 14px;
    font-family:'JetBrains Mono',monospace; font-size:11px; color:#94a3b8;
    pointer-events:none; display:none;
    min-width:200px;
  }}
  #ohlc-tooltip .tt-row {{ display:flex; justify-content:space-between; gap:16px; margin-bottom:3px; }}
  #ohlc-tooltip .tt-lbl {{ color:#475569; }}

  /* ─ DIVIDER BETWEEN MAIN & VOLUME ─ */
  #vol-chart {{ width:100%; height:90px; border-top:1px solid rgba(148,163,184,0.05); }}
</style>
</head>
<body>
<div id="toolbar">
  <span class="tb-sym">{symbol_upper}</span>
  <div class="tb-sep"></div>
  <span class="tb-price {'up' if chg>=0 else 'down'}" id="tb-last">{price:.5f}</span>
  <span class="tb-chg {'bg-up up' if chg>=0 else 'bg-down down'}">{chg:+.3f}%</span>
  <div class="tb-sep"></div>
  <span class="tb-tf">{t_frame.upper()}</span>
  <div class="tb-ohlc">
    <span><span class="ohlc-lbl">O </span><span class="o-val" id="hd-o">{p_open:.5f}</span></span>
    <span><span class="ohlc-lbl">H </span><span class="h-val" id="hd-h">{p_high:.5f}</span></span>
    <span><span class="ohlc-lbl">L </span><span class="l-val" id="hd-l">{p_low:.5f}</span></span>
    <span><span class="ohlc-lbl">C </span><span id="hd-c">{price:.5f}</span></span>
  </div>
</div>

<div style="position:relative;">
  <div id="chart"></div>
  <div id="timer-badge">NEXT ──:──</div>
  <div id="ohlc-tooltip"></div>
</div>
<div id="vol-chart"></div>

<script>
// ── MAIN CHART ──────────────────────────────────
const CHART_H = 560;
const VOL_H   = 90;

const mainChart = LightweightCharts.createChart(document.getElementById('chart'), {{
  width:  window.innerWidth,
  height: CHART_H,
  layout: {{
    background: {{ type:'solid', color:'#0d111d' }},
    textColor:  '#475569',
    fontFamily: "'JetBrains Mono', monospace",
    fontSize:   11,
  }},
  grid: {{
    vertLines: {{ color:'rgba(148,163,184,0.04)' }},
    horzLines: {{ color:'rgba(148,163,184,0.04)' }},
  }},
  crosshair: {{
    mode: LightweightCharts.CrosshairMode.Normal,
    vertLine: {{ color:'rgba(148,163,184,0.3)', style:0, width:1, labelBackgroundColor:'#1e293b' }},
    horzLine: {{ color:'rgba(148,163,184,0.3)', style:0, width:1, labelBackgroundColor:'#1e293b' }},
  }},
  timeScale: {{
    borderColor: 'rgba(148,163,184,0.07)',
    timeVisible: true,
    secondsVisible: false,
    fixLeftEdge: false,
    fixRightEdge: false,
  }},
  rightPriceScale: {{
    borderColor: 'rgba(148,163,184,0.07)',
    scaleMargins: {{ top:0.08, bottom:0.04 }},
  }},
  handleScroll:  {{ mouseWheel: true, pressedMouseMove: true }},
  handleScale:   {{ mouseWheel: true, pinch: true }},
}});

// ── CANDLES ──────────────────────────────────────
const candleSeries = mainChart.addCandlestickSeries({{
  upColor:         '#34d399',
  downColor:       '#f87171',
  borderUpColor:   '#34d399',
  borderDownColor: '#f87171',
  wickUpColor:     '#34d399',
  wickDownColor:   '#f87171',
}});
const rawCandles = {candles_js};
candleSeries.setData(rawCandles);

// ── EMA OVERLAYS ─────────────────────────────────
function calcEMA(data, period) {{
  const k   = 2 / (period + 1);
  let ema   = data[0].close;
  const out = [];
  for (const bar of data) {{
    ema = bar.close * k + ema * (1 - k);
    out.push({{ time: bar.time, value: parseFloat(ema.toFixed(5)) }});
  }}
  return out;
}}
if (rawCandles.length > 0) {{
  const ema20Series = mainChart.addLineSeries({{
    color:       'rgba(96,165,250,0.9)',
    lineWidth:   1,
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  }});
  ema20Series.setData(calcEMA(rawCandles, 20));

  const ema50Series = mainChart.addLineSeries({{
    color:       'rgba(167,139,250,0.7)',
    lineWidth:   1,
    lineStyle:   LightweightCharts.LineStyle.Dashed,
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  }});
  ema50Series.setData(calcEMA(rawCandles, 50));
}}

// ── GHOST PREDICTION CANDLES ──────────────────────
const ghostSeries = mainChart.addCandlestickSeries({{
  upColor:         '{ghost_color}22',
  downColor:       '{ghost_color}22',
  borderUpColor:   '{ghost_color}99',
  borderDownColor: '{ghost_color}99',
  wickUpColor:     '{ghost_color}66',
  wickDownColor:   '{ghost_color}66',
}});
ghostSeries.setData({ghost_candles_js});
mainChart.timeScale().fitContent();

// ── VOLUME CHART ──────────────────────────────────
const volChart = LightweightCharts.createChart(document.getElementById('vol-chart'), {{
  width:  window.innerWidth,
  height: VOL_H,
  layout: {{
    background: {{ type:'solid', color:'#0d111d' }},
    textColor:  '#334155',
    fontFamily: "'JetBrains Mono', monospace",
    fontSize:   10,
  }},
  grid: {{
    vertLines: {{ visible: false }},
    horzLines: {{ color:'rgba(148,163,184,0.04)' }},
  }},
  crosshair: {{
    mode: LightweightCharts.CrosshairMode.Normal,
    vertLine: {{ color:'rgba(148,163,184,0.2)', style:0, width:1, labelBackgroundColor:'#1e293b' }},
    horzLine: {{ visible: false, labelVisible: false }},
  }},
  timeScale: {{
    borderColor: 'rgba(148,163,184,0.07)',
    timeVisible: true,
    visible: false,
  }},
  rightPriceScale: {{
    borderColor: 'rgba(148,163,184,0.07)',
    scaleMargins: {{ top:0.1, bottom:0 }},
  }},
  handleScroll: false, handleScale: false,
}});

const volSeries = volChart.addHistogramSeries({{
  priceFormat: {{ type:'volume' }},
  priceScaleId: 'right',
}});
const volData = rawCandles.map((c, i) => {{
  const up = c.close >= c.open;
  return {{
    time:  c.time,
    value: Math.abs(c.high - c.low) * 1e5,
    color: up ? 'rgba(52,211,153,0.35)' : 'rgba(248,113,113,0.35)',
  }};
}});
volSeries.setData(volData);

// Sync timescales
mainChart.timeScale().subscribeVisibleLogicalRangeChange(range => {{
  if (range !== null) volChart.timeScale().setVisibleLogicalRange(range);
}});
volChart.timeScale().subscribeVisibleLogicalRangeChange(range => {{
  if (range !== null) mainChart.timeScale().setVisibleLogicalRange(range);
}});

// ── CROSSHAIR OHLC TOOLTIP ────────────────────────
const tooltip = document.getElementById('ohlc-tooltip');
mainChart.subscribeCrosshairMove(param => {{
  if (!param.time || !param.seriesData.has(candleSeries)) {{
    tooltip.style.display = 'none';
    return;
  }}
  const bar = param.seriesData.get(candleSeries);
  const up  = bar.close >= bar.open;
  tooltip.style.display = 'block';
  tooltip.innerHTML = `
    <div class="tt-row"><span class="tt-lbl">O</span><span class="o-val">${{bar.open.toFixed(5)}}</span></div>
    <div class="tt-row"><span class="tt-lbl">H</span><span class="h-val">${{bar.high.toFixed(5)}}</span></div>
    <div class="tt-row"><span class="tt-lbl">L</span><span class="l-val">${{bar.low.toFixed(5)}}</span></div>
    <div class="tt-row"><span class="tt-lbl">C</span><span class="${{up?'up':'down'}}">${{bar.close.toFixed(5)}}</span></div>
    <div class="tt-row" style="margin-top:4px;border-top:1px solid rgba(148,163,184,0.08);padding-top:4px;">
      <span class="tt-lbl">CHG</span>
      <span class="${{up?'up':'down'}}">${{((bar.close-bar.open)/bar.open*10000).toFixed(1)}} pips</span>
    </div>`;
}});

// ── RESIZE ────────────────────────────────────────
window.addEventListener('resize', () => {{
  mainChart.applyOptions({{ width: window.innerWidth }});
  volChart.applyOptions({{ width: window.innerWidth }});
}});

// ── COUNTDOWN TIMER ───────────────────────────────
const TF = "{t_frame}";
let mins  = TF.includes('min')  ? parseInt(TF) :
            TF.includes('hour') ? 60 : 1440;
const badge = document.getElementById('timer-badge');
function tick() {{
  const now     = Date.now();
  const period  = mins * 60000;
  const diff    = Math.ceil(now / period) * period - now;
  const mm      = String(Math.floor(diff/60000)).padStart(2,'0');
  const ss      = String(Math.floor((diff%60000)/1000)).padStart(2,'0');
  badge.textContent = `NEXT  ${{mm}}:${{ss}}`;
}}
setInterval(tick, 1000);
tick();
</script>
</body>
</html>"""

# ── 9. RENDER ───────────────────────────────────────────────────
if not cleaned_candles:
    st.markdown("""
    <div style="
        border:1px solid rgba(251,191,36,0.3);
        background:rgba(251,191,36,0.05);
        border-radius:10px; padding:1.2rem 1.5rem;
        color:#fbbf24; font-family:'JetBrains Mono',monospace;
        font-size:0.8rem; letter-spacing:0.05em;
    ">
    ● ENGINE OFFLINE — Run <strong>python ctrader_pulse_v2_bridge.py</strong> to start the live data stream.
    </div>""", unsafe_allow_html=True)
else:
    st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
    components.html(chart_html, height=660, scrolling=False)
    st.markdown('</div>', unsafe_allow_html=True)

# ── 10. STRATEGY LOG ────────────────────────────────────────────
if not df_preds.empty:
    latest = df_preds.iloc[-1]
    is_up  = str(latest['predicted_dir']).upper() == "UP"
    lclr   = "#34d399" if is_up else "#f87171"
    st.markdown(f"""
    <div class="slog" style="--lclr:{lclr};">
        <div class="slog-title">⚡ INSTITUTIONAL STRATEGY LOG</div>
        <div class="slog-text">{str(latest['ai_reply']).replace('|','<br>')}</div>
    </div>""", unsafe_allow_html=True)

time.sleep(5)
st.rerun()
