import { useState, useEffect, useRef, useCallback, useMemo, memo } from 'react'
import { createChart, CandlestickSeries } from 'lightweight-charts'
import { Zap } from 'lucide-react'
import './App.css'

const WS_URL = 'ws://localhost:8002/ws'
const TF_OPTIONS = ['1min', '3min', '5min']
const TF_WINDOW_SIZE = 10
const TF_MINUTES = { '1min': 1, '3min': 3, '5min': 5 }
const TF_LABELS = { '1min': '1M', '3min': '3M', '5min': '5M' }
const TF_COLORS = { '1min': '#3b82f6', '3min': '#10b981', '5min': '#a855f7' }
const IST_OFFSET = 5.5 * 60 * 60 // IST = UTC+5:30 in seconds

const THEME = {
  bg: '#05080f',
  panel: '#0c1220',
  panelAlt: '#101828',
  border: '#1a2438',
  text: '#e8edf5',
  textDim: '#5a6b85',
  chartBg: '#0c1220',
  gridLine: '#111d2e',
  up: '#00e68a',
  down: '#ff4d6a',
  accent: '#00c8ff',
  gold: '#ffb800',
  predUp: '#38bdf8',
  predDown: '#0ea5e9',
}

function CountdownRing({ seconds, totalSeconds, color }) {
  const radius = 14
  const circumference = 2 * Math.PI * radius
  const progress = Math.max(0, Math.min(1, seconds / totalSeconds))
  const offset = circumference * (1 - progress)
  return (
    <svg width="36" height="36" className="countdown-ring-svg">
      <circle cx="18" cy="18" r={radius} fill="none" stroke="#1a2438" strokeWidth="3" />
      <circle cx="18" cy="18" r={radius} fill="none" stroke={seconds <= 5 ? '#ff4d6a' : color} strokeWidth="3" strokeLinecap="round" strokeDasharray={circumference} strokeDashoffset={offset} style={{ transform: 'rotate(-90deg)', transformOrigin: '50% 50%', transition: 'stroke-dashoffset 1s linear, stroke 0.3s' }} />
    </svg>
  )
}

function AccuracyRing({ winRate }) {
  const radius = 17
  const circumference = 2 * Math.PI * radius
  const offset = circumference * (1 - winRate / 100)
  const color = winRate >= 60 ? '#00e68a' : winRate >= 40 ? '#ffb800' : '#ff4d6a'
  return (
    <div className="accuracy-ring">
      <svg width="42" height="42"><circle cx="21" cy="21" r={radius} className="ar-bg" /><circle cx="21" cy="21" r={radius} className="ar-fill" stroke={color} strokeDasharray={circumference} strokeDashoffset={offset} /></svg>
      <div className="ar-text" style={{ color }}>{winRate.toFixed(0)}%</div>
    </div>
  )
}

const VictoryZonePod = ({ type, data, isSonic }) => {
  const isPump = type === 'PUMP';
  const color = isPump ? THEME.up : THEME.down;
  const shadow = isSonic ? `0 0 30px ${color}66` : 'none';
  const podClass = ['victory-pod', isSonic ? 'sonic-flash' : ''].filter(Boolean).join(' ');

  return (
    <div className={podClass} style={{ 
        border: `1px solid ${color}33`, 
        background: 'rgba(12,18,32,0.7)', 
        borderRadius: '8px', 
        padding: '14px', 
        flex: 1, 
        boxShadow: shadow, 
        transition: 'all 0.5s ease',
        position: 'relative',
        minWidth: '400px'
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '15px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <div style={{ width: '10px', height: '10px', borderRadius: '50%', background: color, boxShadow: `0 0 10px ${color}` }} />
          <span style={{ fontSize: '12px', fontWeight: '900', color: color, letterSpacing: '1px' }}>{type} VICTORY ZONE</span>
        </div>
        <span style={{ fontSize: '10px', fontWeight: '800', color: color, opacity: 0.6, letterSpacing: '1px' }}>SCANNING</span>
      </div>
      
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        {['1min', '3min', '5min'].map(tf => {
          const status = data?.[tf] || 'SCANNING';
          const val = data?.[`${tf}_val`] || 0;
          const label = tf === '1min' ? 'Next Candle' : tf === '3min' ? 'Medium Impact' : 'Big Impact';
          const isLocked  = status.includes('LOCKED');
          const isPrelim  = status.includes('PRELIM');
          const isBuilding = status.includes('BUILDING');
          const isLeading = status.includes('LEADING');
          const statusColor = isLocked ? '#fff' : isPrelim ? '#facc15' : isBuilding ? '#64748b' : isLeading ? color : '#475569';
          const statusIcon  = isLocked ? '🏆' : isPrelim ? '🟡' : isBuilding ? '⏳' : isLeading ? '🔥' : '⚔️';
          const statusLabel = isLocked ? 'LOCKED' : isPrelim ? 'PRELIM' : isBuilding ? 'BUILDING' : isLeading ? 'LEADING' : 'SCANNING';
          
          return (
            <div key={tf} style={{ 
                background: 'rgba(255,255,255,0.03)', 
                padding: '10px 15px', 
                borderRadius: '6px', 
                display: 'flex', 
                justifyContent: 'space-between', 
                alignItems: 'center',
                border: isLocked ? `1px solid ${color}44` : isPrelim ? '1px solid #facc1544' : '1px solid transparent'
            }}>
              <span style={{ fontSize: '11px', fontWeight: '700', color: '#e2e8f0' }}>{tf.toUpperCase()} ({label})</span>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span style={{ fontSize: '11px', fontWeight: '900', color: statusColor }}>
                  {statusIcon} {statusLabel} ({val.toFixed(0)}%)
                </span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function GhostCandle({ data, isLocked }) {
  if (!data) return null;
  const { body, top, bot, color, pip_target, target_price, signal_phase, physics_edge } = data;
  const themeColor = color === 'green' ? THEME.up : THEME.down;
  
  // Dynamic scaling based on pip target (5px per pip, min 60px, max 140px)
  const candleHeight = Math.max(60, Math.min(140, (pip_target || 5) * 6));

  return (
    <div style={{ 
      display: 'flex', 
      flexDirection: 'column', 
      alignItems: 'center', 
      width: '40px', 
      height: `${candleHeight}px`, 
      position: 'relative',
      margin: '25px 0 15px 0',
      opacity: isLocked ? 1 : 0.8,
      filter: isLocked ? `drop-shadow(0 0 15px ${themeColor}aa)` : 'none',
      transition: 'all 0.8s cubic-bezier(0.4, 0, 0.2, 1)'
    }}>
      {/* Target Price & Pip Badge Overlay */}
      <div style={{ 
          position: 'absolute', 
          top: '-35px', 
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: '2px',
          zIndex: 10
      }}>
        <div style={{ 
            background: isLocked ? themeColor : 'rgba(255,255,255,0.05)', 
            color: isLocked ? '#000' : themeColor,
            fontSize: '9px', 
            fontWeight: '900', 
            padding: '2px 8px', 
            borderRadius: '4px',
            boxShadow: isLocked ? `0 0 10px ${themeColor}` : 'none',
            whiteSpace: 'nowrap',
        }}>
          🎯 {pip_target || 0} PIPS
        </div>
        {target_price && (
          <div style={{ color: '#fff', fontSize: '10px', fontWeight: '900', letterSpacing: '0.5px' }}>
            {target_price}
          </div>
        )}
      </div>

      {/* Institutional Edge Meter (Physics conviction) */}
      {physics_edge > 0 && (
        <div style={{ 
          position: 'absolute', 
          left: '-50px', 
          height: '100%', 
          width: '4px', 
          background: 'rgba(255,255,255,0.1)',
          borderRadius: '2px',
          overflow: 'hidden'
        }}>
          <div style={{ 
            height: `${physics_edge}%`, 
            width: '100%', 
            background: themeColor, 
            boxShadow: `0 0 8px ${themeColor}`,
            position: 'absolute',
            bottom: 0,
            transition: 'height 0.5s ease'
          }} />
          <div style={{ position: 'absolute', top: '-12px', left: '-15px', fontSize: '7px', fontWeight: '900', color: themeColor }}>INST.</div>
        </div>
      )}

      {/* Wick (Full Height) */}
      <div style={{ 
        position: 'absolute', 
        width: '2px', 
        height: '100%', 
        background: themeColor, 
        left: '50%', 
        transform: 'translateX(-50%)',
        opacity: 0.6
      }} />
      
      {/* Top Wick Specific Part */}
      <div style={{ width: '1px', height: `${top}%`, background: themeColor, zIndex: 1 }} />
      
      {/* Body */}
      <div style={{ 
        width: '18px', 
        height: `${Math.max(6, body)}%`, 
        background: themeColor, 
        borderRadius: '2px',
        zIndex: 2,
        boxShadow: isLocked ? `0 0 15px ${themeColor}` : 'none',
        border: `1px solid rgba(255,255,255,0.2)`
      }} />
      
      {/* Bottom Wick Specific Part */}
      <div style={{ width: '1px', height: `${bot}%`, background: themeColor, zIndex: 1 }} />

      <div style={{ 
        position: 'absolute', 
        bottom: '-20px', 
        display: 'flex', 
        gap: '8px', 
        fontSize: '8px', 
        fontWeight: '900', 
        color: '#94a3b8',
        whiteSpace: 'nowrap'
      }}>
        <span>BODY:{body}%</span>
        <span>WICK:{top+bot}%</span>
      </div>
    </div>
  );
}

const NextCandlePredictor = ({ data: rawData }) => {
  const data = rawData || { PUMP: {}, DUMP: {} };

  const renderCandleBox = (tf, label) => {
    const targetCandle = data[`${tf}_target_candle`];
    const visual = data[`${tf}_visual`];
    const pStatus = data.PUMP?.[tf] || '';
    const dStatus = data.DUMP?.[tf] || '';
    const isLocked = pStatus.includes('LOCKED') || dStatus.includes('LOCKED');
    const isLeading = pStatus.includes('LEADING') || dStatus.includes('LEADING');
    const isPrelim = pStatus.includes('PRELIM') || dStatus.includes('PRELIM');
    
    let color = '#475569';
    if (targetCandle?.includes('BULL') || targetCandle?.includes('HAMMER') || targetCandle?.includes('PIN BAR') || targetCandle?.includes('THRUST')) color = THEME.up;
    if (targetCandle?.includes('BEAR') || targetCandle?.includes('SHOOTING') || targetCandle?.includes('HANGING') || targetCandle?.includes('DUMP')) color = THEME.down;
    
    return (
      <div key={tf} style={{ 
        flex: 1, 
        background: 'rgba(12,18,32,0.9)', 
        border: isLocked ? `1px solid ${color}66` : isPrelim ? `1px solid #facc1544` : '1px solid rgba(255,255,255,0.05)',
        borderRadius: '8px',
        padding: '15px 10px 25px 10px',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        gap: '10px',
        boxShadow: isLocked ? `0 0 20px ${color}33` : isPrelim ? '0 0 10px rgba(250,204,21,0.1)' : 'none',
        transition: 'all 0.3s ease',
        minHeight: '180px'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <div style={{ width: '8px', height: '8px', borderRadius: '50%', background: isLocked ? color : isPrelim ? '#facc15' : '#334155', boxShadow: isLocked ? `0 0 8px ${color}` : isPrelim ? '0 0 8px #facc15' : 'none' }}></div>
          <span style={{ fontSize: '11px', fontWeight: '900', color: '#cbd5e1', letterSpacing: '1px' }}>{label} PREDICTION</span>
        </div>
        
        {/* Visual Ghost Candle Rendering */}
        {(isLocked || isLeading || isPrelim) && visual ? (
          <GhostCandle data={visual} isLocked={isLocked} />
        ) : (
          <div style={{ height: '80px', display: 'flex', alignItems: 'center', justifyContent: 'center', opacity: 0.2 }}>
            <Zap size={24} color="#475569" />
          </div>
        )}

        {(isLocked || isLeading) && targetCandle ? (
          <div className={isLocked ? "sonic-flash" : ""} style={{ 
            fontSize: '11px', 
            fontWeight: '900', 
            color: isLocked ? '#fff' : color, 
            textAlign: 'center', 
            textShadow: isLocked ? `0 0 10px ${color}` : 'none', 
            letterSpacing: '0.5px',
            marginTop: '10px',
            textTransform: 'uppercase'
          }}>
            {isLocked ? '🏆 ' : '🔥 '}{targetCandle}
          </div>
        ) : (
          <div style={{ fontSize: '11px', fontWeight: '700', color: '#475569', letterSpacing: '0.5px' }}>SCANNING PHYSICS...</div>
        )}
      </div>
    );
  };

  return (
    <div style={{ display: 'flex', gap: '12px', marginTop: '12px', width: '100%', padding: '0 10px' }}>
      {renderCandleBox('1min', '1M')}
      {renderCandleBox('3min', '3M')}
      {renderCandleBox('5min', '5M')}
    </div>
  );
};

const VictoryDashboard = ({ victoryData }) => {
  // Always render — use default fallback when market is closed / no data
  const data = victoryData || {
    PUMP: { '1min': 'SCANNING', '3min': 'SCANNING', '5min': 'SCANNING', '1min_val': 0, '3min_val': 0, '5min_val': 0 },
    DUMP: { '1min': 'SCANNING', '3min': 'SCANNING', '5min': 'SCANNING', '1min_val': 0, '3min_val': 0, '5min_val': 0 },
    speed: 0, speed_label: '🐢 STEADY', strength_label: '⚠️ WAITING'
  };
  const isSonic = data.speed_label === '⚡ SONIC';

  const renderRows = (type) => {
    const zoneData = data[type];
    const color = type === 'PUMP' ? THEME.up : THEME.down;
    return ['1min', '3min', '5min'].map(tf => {
      const status = zoneData?.[tf] || 'SCANNING';
      const val = zoneData?.[`${tf}_val`] || 0;
      const short = tf === '1min' ? '1M' : tf === '3min' ? '3M' : '5M';
      const isLocked   = status.includes('LOCKED');
      const isPrelim   = status.includes('PRELIM');
      const isBuilding = status.includes('BUILDING');
      const isLeading  = status.includes('LEADING');
      const targetCandle = data[`${tf}_target_candle`];
      const statusColor = isLocked ? '#fff' : isPrelim ? '#facc15' : isBuilding ? '#64748b' : isLeading ? color : '#475569';
      const statusIcon  = isLocked ? '🏆' : isPrelim ? '🟡' : isBuilding ? '⏳' : isLeading ? '🔥' : '⚔️';
      const statusLabel = isLocked ? 'LOCKED' : isPrelim ? 'PRELIM' : isBuilding ? 'BUILDING' : isLeading ? 'LEADING' : 'SCANNING';
      return (
        <div key={tf} style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '3px 8px', borderRadius: '4px', background: isLocked ? `${color}15` : isPrelim ? 'rgba(250,204,21,0.08)' : 'rgba(255,255,255,0.02)', marginBottom: '2px' }}>
          <span style={{ fontSize: '10px', fontWeight: '700', color: '#94a3b8', minWidth: '20px' }}>{short}</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <span style={{ fontSize: '10px', fontWeight: '900', color: statusColor }}>
              {statusIcon} {statusLabel}
            </span>
            <span style={{color: '#64748b', fontWeight: '700', fontSize: '10px', width: '35px', textAlign: 'right'}}>
              ({val.toFixed(0)}%)
            </span>
          </div>
        </div>
      )
    })
  }

  return (
    <div className={isSonic ? 'sonic-flash' : ''} style={{
      display: 'flex', gap: '1px',
      background: 'rgba(5,8,15,0.95)',
      borderBottom: '1px solid rgba(255,255,255,0.06)',
      padding: '8px 12px',
      flexShrink: 0,
    }}>
      {/* PUMP */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '2px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '3px' }}>
          <div style={{ width: '7px', height: '7px', borderRadius: '50%', background: THEME.up, boxShadow: `0 0 6px ${THEME.up}` }} />
          <span style={{ fontSize: '9px', fontWeight: '900', color: THEME.up, letterSpacing: '1px' }}>PUMP ZONE</span>
        </div>
        {renderRows('PUMP')}
      </div>

      {/* TIMEFRAME FUEL (Split PUMP/DUMP) */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '2px', alignItems: 'center', margin: '0 6px', width: '85px' }}>
         <div style={{ fontSize: '8px', color: '#64748b', fontWeight: '900', letterSpacing: '1px', marginBottom: '3px', display: 'flex', justifyContent: 'space-between', width: '100%' }}>
            <span style={{ color: THEME.up }}>PUMP</span>
            <span style={{ color: THEME.down }}>DUMP</span>
         </div>
         {['1min', '3min', '5min'].map(tf => {
            const pFuel = data[`${tf}_p_fuel`] || 0;
            const dFuel = data[`${tf}_d_fuel`] || 0;
            return (
              <div key={`mom-${tf}`} style={{ 
                padding: '3px 0', 
                height: '14px', 
                display: 'flex', 
                alignItems: 'center', 
                justifyContent: 'space-between', 
                width: '100%',
                background: 'rgba(255,255,255,0.02)',
                borderRadius: '4px',
                padding: '2px 4px'
              }}>
                 <span style={{ fontSize: '9px', color: THEME.up, fontWeight: 900 }}>{pFuel}%</span>
                 <span style={{ fontSize: '11px', opacity: 0.8 }}>{data[`${tf}_mom`] || '🐢'}</span>
                 <span style={{ fontSize: '9px', color: THEME.down, fontWeight: 900 }}>{dFuel}%</span>
              </div>
            )
         })}
      </div>

      {/* DUMP */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '2px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '3px' }}>
          <div style={{ width: '7px', height: '7px', borderRadius: '50%', background: THEME.down, boxShadow: `0 0 6px ${THEME.down}` }} />
          <span style={{ fontSize: '9px', fontWeight: '900', color: THEME.down, letterSpacing: '1px' }}>DUMP ZONE</span>
        </div>
        {renderRows('DUMP')}
      </div>

      {/* Speed HUD (compact) */}
      <div style={{ width: '90px', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', borderLeft: '1px solid rgba(255,255,255,0.06)', paddingLeft: '10px', gap: '2px' }}>
        <span style={{ fontSize: '8px', color: '#00a3ff', fontWeight: '900', letterSpacing: '0.5px' }}>SPEED</span>
        <span style={{ fontSize: '11px', fontWeight: '900', color: '#fff' }}>{data.speed_label}</span>
        <span style={{ fontSize: '9px', color: '#ffb800', fontWeight: '900' }}>{data.strength_label?.split(' ')[0]}</span>
      </div>
    </div>
  )
}

const SignalCard = memo(({ tf, pulse, wallData, countdown, totalSec, isActive, onClick, smtData, price, tickAge }) => {
  const wallDisplay = wallData || { type: 'NONE', size: 'NONE', intensity: 0 }
  const fvgData = pulse?.fvg || { type: 'NONE' }
  const dxyData = pulse?.dxy || { trend: 'NEUTRAL' }
  const dir = pulse?.direction || 'NEUTRAL'
  const isLocked = pulse?.signal_locked || false
  const physicsRadar = pulse?.physics_radar || 'NONE'
  const tfColor = TF_COLORS[tf]
 
  const color = dir === 'UP' ? THEME.up : dir === 'DOWN' ? THEME.down : THEME.textDim
  const isCalc = dir === 'NEUTRAL' || (!isLocked && !pulse?.probability)
  const statusLabel = dir === 'NEUTRAL' ? 'SCANNING' : (isCalc ? 'IDLE' : dir)

  const cls = ['signal-card', isActive ? 'active' : '', isLocked ? 'locked' : '', isCalc ? 'calculating-shimmer' : '', physicsRadar !== 'NONE' ? 'physics-alert' : ''].filter(Boolean).join(' ')
  const fmtTime = (s) => { if (s == null || isNaN(s)) return '--:--'; const m = Math.floor(s / 60); const sec = s % 60; return `${m}:${sec.toString().padStart(2, '0')}` }

  return (
    <div className={cls} onClick={onClick}>
      <div className="sc-header">
        <span className={`sc-tf-badge tf-${tf}`}>{TF_LABELS[tf]}</span>
        <span className={`sc-status ${isLocked ? 'locked' : 'calculating'}`}>
          {dir === 'NEUTRAL' ? '🔬 ANALYZING DEPTH' : (isLocked ? '🎯 LOCKED' : `🧪 WARMING UP ${pulse?.warmup_progress || 0}%`)}
        </span>
      </div>
      <div className="sc-body">
        <div className="sc-direction">
          <span className={`sc-arrow ${dir === 'UP' ? 'up' : dir === 'DOWN' ? 'down' : 'neutral'}`}>
            {dir === 'UP' ? '▲' : dir === 'DOWN' ? '▼' : '●'}
          </span>
          <span className="sc-dir-label" style={{ color }}>{statusLabel}</span>
        </div>

        <div className="sc-metrics-center" style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '4px' }}>
            {/* 🛰️ PHYSICS ALERTS: FULL DETAILED BOX */}
            {physicsRadar !== 'NONE' && (
              <div style={{ background: physicsRadar.includes('TOP') ? 'rgba(255,68,68,0.2)' : 'rgba(0,194,115,0.2)', border: '1px solid currentColor', borderRadius: '4px', padding: '3px 6px', textAlign: 'center', color: physicsRadar.includes('TOP') ? '#ff4d6a' : '#00e68a' }}>
                <div style={{ fontSize: '6.8px', fontWeight: '900', textTransform: 'uppercase', lineHeight: '1.2', whiteSpace: 'normal' }}>
                    {physicsRadar === 'REVERSAL_TOP' ? '🛑 TOP REVERSAL (BEARISH)' :
                     physicsRadar === 'REVERSAL_BOTTOM' ? '🚀 BOTTOM REVERSAL (BULLISH)' : '⚠️ PHYSICS RADAR active'}
                </div>
              </div>
            )}

            {/* 🛡️ HUNT ALERTS: FULL DETAILED BOX */}
            {pulse?.stop_hunt && pulse.stop_hunt !== 'NONE' && (
              <div style={{ background: 'rgba(255,184,0,0.15)', border: '1px solid #ffb800', borderRadius: '4px', padding: '3px 6px', textAlign: 'center', color: '#ffb800' }}>
                 <div style={{ fontSize: '6.8px', fontWeight: '900', textTransform: 'uppercase', lineHeight: '1.2', whiteSpace: 'normal' }}>
                    🛡️ {pulse.stop_hunt.replace('_', ' ')}: LIQUIDITY SWEPT
                 </div>
              </div>
            )}

            <div className="sc-metrics-row" style={{ display: 'flex', gap: '8px' }}>
                <div className="sc-m-box" style={{ background: 'rgba(255,255,255,0.03)', padding: '4px 8px', borderRadius: '4px', flex: 1 }}>
                    <span className="sc-m-label" style={{ fontSize: '8px', color: THEME.textDim, fontWeight: '700' }}>CONFIDENCE</span>
                    <span className="sc-m-val" style={{ fontSize: '14px', fontWeight: '900', color: isCalc ? THEME.textDim : color }}>{isCalc ? '--' : `${pulse?.probability?.toFixed(1) || '0.0'}%`}</span>
                </div>
                <div className="sc-m-box" style={{ background: 'rgba(255,255,255,0.03)', padding: '4px 8px', borderRadius: '4px', flex: 1 }}>
                    <span className="sc-m-label" style={{ fontSize: '8px', color: THEME.textDim, fontWeight: '700' }}>MFI DELTA</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                        <div style={{ width: '6px', height: '6px', borderRadius: '50%', background: (pulse?.mfi || 0) > 0 ? THEME.up : THEME.down }} />
                        <span className="sc-m-val" style={{ fontSize: '14px', fontWeight: '900', color: THEME.gold }}>{Math.round(pulse?.mfi || 0)}%</span>
                    </div>
                </div>
            </div>
        </div>

        {/* ── QUANTUM SNIPER CARD ─────────────────────────── */}
        <div style={{
            border: `1px solid ${wallDisplay?.action === 'UP' ? THEME.up : wallDisplay?.action === 'DOWN' ? THEME.down : 'rgba(255,255,255,0.1)'}`,
            background: 'rgba(0,0,0,0.45)',
            borderRadius: '6px',
            padding: '7px 8px',
            marginTop: '6px',
            position: 'relative',
            overflow: 'hidden',
            boxShadow: wallDisplay?.prob > 85
                ? `0 0 22px ${wallDisplay.action === 'UP' ? '#00ffd5aa' : '#ff00aaaa'}`
                : wallDisplay?.action !== 'NONE' && wallDisplay?.action
                    ? `0 0 8px ${wallDisplay.action === 'UP' ? THEME.up : THEME.down}44`
                    : 'none',
            transition: 'box-shadow 0.6s ease'
        }}>
            {/* Neon scan line on high prob */}
            {wallDisplay?.prob > 85 && (
                <div style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '1px', background: `linear-gradient(90deg, transparent, ${wallDisplay.action === 'UP' ? '#00ffd5' : '#ff00aa'}, transparent)`, animation: 'scan 2s linear infinite' }} />
            )}

            {/* Header row */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '5px', borderBottom: '1px solid rgba(255,255,255,0.06)', paddingBottom: '4px' }}>
                <span style={{ fontSize: '7px', fontWeight: '900', color: THEME.gold, letterSpacing: '0.5px' }}>⚡ QUANTUM SNIPER</span>
                <span style={{ fontSize: '6px', color: tickAge > 10 ? THEME.gold : THEME.textDim }}>{tickAge > 40 ? '⚠️ STUCK' : `LIVE ${tickAge}s`}</span>
            </div>

            {/* Bullet rows */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>

                {/* 1. WALL EAT STATUS */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>🧱 WALL EAT</span>
                    <span style={{ fontSize: '8px', fontWeight: '900', color: wallDisplay?.action === 'UP' ? THEME.up : wallDisplay?.action === 'DOWN' ? THEME.down : THEME.textDim }}>
                        {(!wallDisplay || wallDisplay.size === 'SCANNING' || wallDisplay.size === 'NONE') ? 'SCANNING...' : wallDisplay.size}
                    </span>
                </div>

                {/* 2. SPEED */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>📡 SPEED</span>
                    <span style={{ fontSize: '8px', fontWeight: '700', color: '#fff' }}>{wallDisplay?.tps || '0.0'} t/s</span>
                </div>

                {/* 3. PRESSURE */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>🔥 PRESSURE</span>
                    <div style={{ flex: 1, height: '4px', background: 'rgba(255,255,255,0.07)', borderRadius: '2px', overflow: 'hidden' }}>
                        <div style={{ height: '100%', width: `${wallDisplay?.pressure || pulse?.pressure || 0}%`, background: `linear-gradient(90deg, ${THEME.gold}, #ff5722)`, borderRadius: '2px', transition: 'width 0.5s ease' }} />
                    </div>
                    <span style={{ fontSize: '6px', color: (wallDisplay?.pressure || 0) > 80 ? THEME.gold : THEME.textDim, width: '22px', textAlign: 'right' }}>{wallDisplay?.pressure || 0}%</span>
                </div>

                {/* 4. ENTROPY → ORDER */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>🧬 ENTROPY</span>
                    <span style={{ fontSize: '7.5px', fontWeight: '800', color: (wallDisplay?.entropy || 1) < 0.3 ? '#00ffd5' : (wallDisplay?.entropy || 1) < 0.6 ? THEME.gold : '#8892b0' }}>
                        {wallDisplay?.entropy != null ? ((wallDisplay.entropy < 0.3) ? '🐋 WHALE' : (wallDisplay.entropy < 0.6) ? '⚡ MIXED' : '🌀 CHAOS') : '---'}
                    </span>
                </div>

                {/* 5. ENERGY BAR */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>⚡ ENERGY</span>
                    <div style={{ flex: 1, height: '4px', background: 'rgba(255,255,255,0.07)', borderRadius: '2px', overflow: 'hidden' }}>
                        <div style={{ height: '100%', width: `${wallDisplay?.intensity || 0}%`, background: wallDisplay?.action === 'UP' ? THEME.up : wallDisplay?.action === 'DOWN' ? THEME.down : THEME.textDim, borderRadius: '2px', transition: 'width 0.5s ease' }} />
                    </div>
                    <span style={{ fontSize: '6px', color: THEME.textDim, width: '22px', textAlign: 'right' }}>{Math.round(wallDisplay?.intensity || 0)}%</span>
                </div>

                {/* 6. DXY + FVG inline */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>💵 DXY</span>
                    <span style={{ fontSize: '7.5px', fontWeight: '800', color: dxyData.trend === 'BULLISH' ? THEME.up : THEME.down }}>{dxyData.trend === 'BULLISH' ? '▲ BULL' : '▼ BEAR'}</span>
                    {fvgData.type && fvgData.type !== 'NONE' && (
                        <span style={{ fontSize: '6.5px', fontWeight: '700', color: fvgData.type.startsWith('BULL') ? THEME.up : THEME.down, marginLeft: '6px' }}>💠 FVG {fvgData.type.startsWith('BULL') ? 'BULL' : 'BEAR'}</span>
                    )}
                </div>

                {/* 7. CONFIDENCE SCORE */}
                {wallDisplay?.prob != null && wallDisplay.prob > 0 && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: '5px', marginTop: '1px' }}>
                        <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>🎯 CONFIDENCE</span>
                        <span style={{ fontSize: '9px', fontWeight: '900', color: wallDisplay.prob > 85 ? '#00ffd5' : wallDisplay.prob > 65 ? THEME.gold : THEME.textDim }}>
                            {wallDisplay.prob}%
                        </span>
                    </div>
                )}

                {/* 8. LAST VERDICT (PREV) */}
                {wallDisplay?.last_verdict && wallDisplay.last_verdict !== 'PENDING' && (
                    <div style={{ marginTop: '3px', paddingTop: '4px', borderTop: '1px dashed rgba(255,255,255,0.1)', display: 'flex', alignItems: 'center', gap: '5px' }}>
                        <span style={{ fontSize: '6px', color: THEME.textDim, width: '56px', flexShrink: 0 }}>📌 PREV</span>
                        <span style={{ fontSize: '7px', fontWeight: '800', color: wallDisplay.last_verdict.includes('UP') ? THEME.up : wallDisplay.last_verdict.includes('DOWN') ? THEME.down : '#fff' }}>
                            {wallDisplay.last_verdict.replace(/🎯 \dM NEXT: /, '').replace(/ \(Prob:.*?\)/, '')}
                        </span>
                    </div>
                )}
            </div>
        </div>

      </div>

      <div className="sc-footer" style={{ marginTop: 'auto', paddingTop: '8px' }}>
        <div className="sc-countdown" style={{ display: 'flex', alignItems: 'center' }}>
          <CountdownRing seconds={countdown} totalSeconds={totalSec} color={tfColor} />
          <span className={`countdown-text ${countdown <= 5 ? 'critical' : ''}`} style={{ fontSize: '13px', fontWeight: '800', marginLeft: '6px' }}>{fmtTime(countdown)}</span>
        </div>
      </div>
    </div>
  )
})

const CandleChart = memo(({ candles, liveCandle, tf }) => {
  const containerRef = useRef(null); const chartRef = useRef(null); const mainRef = useRef(null);
  useEffect(() => {
    if (!containerRef.current) return
    if (chartRef.current) try { chartRef.current.remove() } catch { }
    const chart = createChart(containerRef.current, { width: containerRef.current.clientWidth, height: containerRef.current.clientHeight || 380, layout: { background: { color: THEME.chartBg }, textColor: THEME.textDim }, grid: { vertLines: { color: THEME.gridLine }, horzLines: { color: THEME.gridLine } }, crosshair: { mode: 0 }, rightPriceScale: { borderColor: THEME.border }, timeScale: { borderColor: THEME.border, timeVisible: true, secondsVisible: false, barSpacing: 14 } })
    mainRef.current = chart.addSeries(CandlestickSeries, { upColor: THEME.up, downColor: THEME.down, borderUpColor: THEME.up, borderDownColor: THEME.down, wickUpColor: THEME.up, wickDownColor: THEME.down, priceFormat: { type: 'price', precision: 5, minMove: 0.00001 } })
    chartRef.current = chart; let rafId; const obs = new ResizeObserver((entries) => { const { width, height } = entries[0].contentRect; if (width === 0 || height === 0) return; cancelAnimationFrame(rafId); rafId = requestAnimationFrame(() => chart.applyOptions({ width, height })) }); obs.observe(containerRef.current); return () => { obs.disconnect(); cancelAnimationFrame(rafId); try { chart.remove() } catch { } }
  }, [tf])
  useEffect(() => {
    if (!mainRef.current || !candles || candles.length === 0) return
    const data = candles.filter(c => c.time && c.open != null).map(c => ({ time: Math.floor(c.time / 1000) + IST_OFFSET, open: c.open, high: c.high, low: c.low, close: c.close })).sort((a, b) => a.time - b.time)
    const cleanData = []; const seen = new Set(); for (const d of data) if (!seen.has(d.time)) { seen.add(d.time); cleanData.push(d) }
    try { mainRef.current.setData(cleanData); chartRef.current?.timeScale().fitContent() } catch (e) { }
  }, [candles, tf])
  useEffect(() => { if (mainRef.current && liveCandle) try { mainRef.current.update({ time: Math.floor(liveCandle.time / 1000) + IST_OFFSET, open: liveCandle.open, high: liveCandle.high, low: liveCandle.low, close: liveCandle.close }) } catch { } }, [liveCandle])
  
  return <div ref={containerRef} className="chart-canvas" />
})

export default function App() {
  const [activeChartSymbol, setActiveChartSymbol] = useState('EURUSD');
  const [status, setStatus] = useState('connecting'); const [price, setPrice] = useState(null); const [smtData, setSmtData] = useState("NONE"); const [activeChart, setActiveChart] = useState('3min'); const [feedFilter, setFeedFilter] = useState('ALL')
  const [candles, setCandles] = useState({ '1min': [], '3min': [], '5min': [] }); const [liveCandles, setLiveCandles] = useState({ '1min': null, '3min': null, '5min': null }); const [predCandles, setPredCandles] = useState({ '1min': null, '3min': null, '5min': null }); const [pulses, setPulses] = useState({ '1min': null, '3min': null, '5min': null }); const [countdowns, setCountdowns] = useState({ '1min': 60, '3min': 180, '5min': 300 })
  const [victoryData, setVictoryData] = useState(null)
  const [predictions, setPredictions] = useState([]); const [accuracy, setAccuracy] = useState({ total: 0, wins: 0, losses: 0, win_rate: 0.0, total_pips: 0 }); const [predAlert, setPredAlert] = useState(null)
  const wsRef = useRef(null); const reconnRef = useRef(null); const serverTsRef = useRef(Date.now()); const lastTickTimeRef = useRef(Date.now())
  // 🔱 WALL LOCK: Store wall independently — only update when direction truly changes, never flicker!
  const wallRef = useRef({ '1min': { type: 'NONE', size: 'NONE', intensity: 0, action: 'NONE' }, '3min': { type: 'NONE', size: 'NONE', intensity: 0, action: 'NONE' }, '5min': { type: 'NONE', size: 'NONE', intensity: 0, action: 'NONE' } })
  const [walls, setWalls] = useState({ '1min': { type: 'NONE', size: 'NONE', intensity: 0, action: 'NONE' }, '3min': { type: 'NONE', size: 'NONE', intensity: 0, action: 'NONE' }, '5min': { type: 'NONE', size: 'NONE', intensity: 0, action: 'NONE' } })
  
  const updateWall = useCallback((tf, newWall) => {
    if (!newWall || !tf) return;
    const cur = wallRef.current[tf];
    const newAction = newWall.action || 'NONE';
    const newSize = newWall.size || 'NONE';
    const newIntensity = newWall.intensity || 0;
    
    // ⏱️ FRONTEND 12-SECOND DIRECTION LOCK (Synced with Backend)
    // Once a wall direction is set, do NOT flip it for 12 seconds.
    // Only SWEEP or ICEBERG can override the lock early.
    const isSpecial = newSize.includes('SWEEP') || newSize.includes('ICEBERG');
    const lockAge = cur._lockedAt ? (Date.now() - cur._lockedAt) / 1000 : 999;
    const isLocked = cur.action !== 'NONE' && lockAge < 12;
    
    if (isLocked && newAction !== 'NONE' && newAction !== cur.action && !isSpecial) {
      return; // ⛔ Blocked — direction lock is active
    }
    
    const directionChanged = newAction !== cur.action;
    const sizeChanged = newSize !== cur.size;
    const intensityChanged = Math.abs(newIntensity - (cur.intensity || 0)) > 8;
    const disappeared = newIntensity <= 5 && (cur.intensity || 0) > 5;
    const verdictChanged = newWall.last_verdict !== cur.last_verdict;
    
    if (directionChanged || sizeChanged || intensityChanged || disappeared || verdictChanged) {
      const lockedAt = directionChanged ? Date.now() : (cur._lockedAt || Date.now());
      wallRef.current[tf] = { ...newWall, _lockedAt: lockedAt };
      setWalls(prev => ({ ...prev, [tf]: { ...newWall } }));
      
      // Update global Victory Data if present in the wall object
      if (newWall.victory_data) {
        setVictoryData(newWall.victory_data);
      }
    }
  }, [])
  
  useEffect(() => { const timer = setInterval(() => { 
    if (!serverTsRef.current) return;
    const nowMs = serverTsRef.current + (Date.now() - (wsRef.current?._lastLocalTs || Date.now())); 
    const newCountdowns = {}; 
    for (const tf in TF_MINUTES) { 
        const tfMs = TF_MINUTES[tf] * 60 * 1000; 
        const timeLeft = (Math.floor(nowMs / tfMs) + 1) * tfMs - nowMs; 
        newCountdowns[tf] = Math.max(0, Math.ceil(timeLeft / 1000)) 
    }; 
    setCountdowns(newCountdowns) 
  }, 1000); return () => clearInterval(timer) }, [])
  const connect = useCallback(() => {
    if (wsRef.current && (wsRef.current.readyState === WebSocket.OPEN || wsRef.current.readyState === WebSocket.CONNECTING)) return
    setStatus('connecting'); if (wsRef.current) try { wsRef.current.close() } catch(e) {}
    const ws = new WebSocket(WS_URL); wsRef.current = ws; ws.onopen = () => { 
      setStatus('live'); lastTickTimeRef.current = Date.now(); clearTimeout(reconnRef.current); 
      // 🔱 SUBSCRIBE TO ALL TARGET SYMBOLS
      ['EURUSD', 'GBPUSD', 'DXY'].forEach(symbol => {
          TF_OPTIONS.forEach(tf => ws.send(JSON.stringify({ type: 'subscribe', symbol, tf })))
      });
      ws._ping = setInterval(() => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: 'ping' })), 20000) 
    }; ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data)
        if (msg.server_ts || msg.ts) {
            const newTs = Number(msg.server_ts || msg.ts);
            if (!isNaN(newTs)) {
                serverTsRef.current = newTs;
                if (wsRef.current) wsRef.current._lastLocalTs = Date.now();
            }
        }
        if (msg.type === 'history') setCandles(prev => ({ ...prev, [msg.tf]: msg.candles || [] }))
        if (msg.type === 'tick') { 
            if (msg.symbol === 'EURUSD' || !msg.symbol) {
                lastTickTimeRef.current = Date.now(); 
                if (msg.price) setPrice(msg.price); 

                // 🔱 CRITICAL FIX: Read wall data from msg.timeframes (Server v8.0 format)
                if (msg.victory_data) {
                    setVictoryData(msg.victory_data);
                }
                if (msg.timeframes) {
                    const tickAge = msg.tick_age ?? 0;
                    for (const [tf, tfData] of Object.entries(msg.timeframes)) {
                        if (tfData && tfData.wall) {
                            updateWall(tf, tfData.wall);
                        }
                        // Merge tick_age into pulses so vitality shows correctly
                        setPulses(prev => ({ ...prev, [tf]: { ...prev[tf], tick_age: tickAge } }));
                    }
                }

                // Legacy per-TF pulse handler (non-heartbeat ticks)
                if (msg.tf) {
                    setLiveCandles(prev => ({ ...prev, [msg.tf]: msg.candle })); 
                    if (msg.pred_candle) setPredCandles(prev => ({ ...prev, [msg.tf]: msg.pred_candle })); 
                    if (msg.pulse) {
                        const { wall: w, ...pulseWithoutWall } = msg.pulse;
                        setPulses(prev => ({ ...prev, [msg.tf]: { ...prev[msg.tf], ...pulseWithoutWall } }))
                        if (w) updateWall(msg.tf, w);
                    }
                }
            }
        }
        if (msg.type === 'prediction') { 
            const targetSymbol = msg.symbol || activeChartSymbol;
            if (targetSymbol === activeChartSymbol) {
                const tf = msg.tf || '3min'; 
                if (msg.pulse) {
                    const { wall: w, ...pulseWithoutWall } = msg.pulse;
                    setPulses(prev => ({ ...prev, [tf]: { ...prev[tf], ...pulseWithoutWall } }));
                    if (w) updateWall(tf, w);
                }
            }
            if (msg.accuracy) setAccuracy(msg.accuracy); 
        }
        if (msg.type === 'pulses') {
             setPulses(prev => {
                 const newPulses = { ...prev };
                 for (const [tf, data] of Object.entries(msg.data)) {
                     const { wall: w, ...dataWithoutWall } = data;
                     newPulses[tf] = { ...newPulses[tf], ...dataWithoutWall };
                     if (w) updateWall(tf, w);
                 }
                 return newPulses;
             });
        }

        if (msg.type === 'accuracy_update') { setAccuracy(msg.stats); if (msg.last_result) setPredictions(prev => prev.map(p => p.target_time === msg.last_result.time ? { ...p, outcome: msg.last_result.outcome, pips_gained: msg.last_result.pips } : p)) }
      } catch { }
    }; ws.onclose = () => { setStatus('error'); clearInterval(ws._ping); reconnRef.current = setTimeout(connect, 4000) }
  }, [])
  useEffect(() => { connect(); const watchdog = setInterval(() => { if (wsRef.current?.readyState === WebSocket.OPEN) { if (Date.now() - lastTickTimeRef.current > 60000) try { wsRef.current.close() } catch(e) {} } }, 15000); return () => { clearInterval(watchdog); clearTimeout(reconnRef.current) } }, [connect])
  const activePulse = pulses[activeChart]; const isChartLocked = activePulse?.signal_locked
  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-left"><span className="logo">⚡ FORX<span className="logo-accent">AI</span></span><div className={`status-dot ${status}`} /><span className="status-text">{status.toUpperCase()}</span></div>
        <div className="topbar-center"><div className="pair-badge"><Zap size={12} /> EURUSD</div></div>
        <div className="topbar-right"><span className="live-price">{price ? price.toFixed(5) : '-.-----'}</span></div>
      </header>
      <div className="signal-cards-row">
        {TF_OPTIONS.map(tf => (
          <SignalCard key={tf} tf={tf} pulse={pulses[tf]} wallData={walls[tf]} countdown={countdowns[tf]} totalSec={TF_MINUTES[tf]*60} isActive={activeChart===tf} price={price} smtData={smtData} onClick={()=>setActiveChart(tf)} tickAge={pulses[tf]?.tick_age ?? 0} />
        ))}
      </div>
      <div className="main-content">
        <div className="chart-area">
          <div className="chart-tabs">{TF_OPTIONS.map(tf => (<button key={tf} className={`chart-tab ${activeChart===tf?'active':''}`} onClick={()=>setActiveChart(tf)}>{TF_LABELS[tf]}</button>))}</div>
          <div className="chart-container">
            <div className="chart-info-bar"><div className="chart-info-left"><span className="chart-pair-label">EURUSD ● {TF_LABELS[activeChart]}</span>{isChartLocked && <span className="chart-pred-badge" style={{ background: activePulse?.direction==='UP'?THEME.up:THEME.down, color: '#000' }}>{activePulse?.direction} SIGNAL LOCKED 🎯</span>}</div></div>
            <VictoryDashboard victoryData={victoryData} />
            <NextCandlePredictor data={victoryData} />
            <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#5a6b85', fontSize: '12px', fontWeight: 'bold', flexDirection: 'column', gap: '10px' }}>
              <span>⚠️ CHART DISABLED</span>
              <span style={{ fontSize: '10px', color: '#ff4d6a' }}>Live Candles Paused for UI Stability</span>
            </div>
          </div>
        </div>
        <div className="sidebar">
          <div className="accuracy-banner"><div className="accuracy-left"><div className="accuracy-label">WIN RATE</div><div className="accuracy-sub">PAST 100 SIGNALS</div></div><AccuracyRing winRate={accuracy.win_rate} /></div>
          <div className="feed-header"><div className="feed-title">SIGNAL FEED</div></div>
          <div className="feed-content">{predictions.length===0?<div style={{textAlign:'center',padding:'40px',opacity:0.3}}>NO SIGNALS</div>:predictions.slice(0,20).map(p=>(<div key={p.id} style={{ padding: '10px', marginBottom: '10px', background: 'rgba(0,0,0,0.2)', borderRadius: '8px', borderLeft: `4px solid ${p.direction==='UP'?THEME.up:THEME.down}` }}>{TF_LABELS[p.tf]} ● {p.direction} ● {p.probability.toFixed(1)}%</div>))}</div>
        </div>
      </div>
    </div>
  )
}
