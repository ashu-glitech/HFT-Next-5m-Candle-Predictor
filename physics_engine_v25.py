# ── 🧱 57-ALPHA WALL PHYSICS ENGINE (UNIFIED v6.6 - V25 MASTER) ──────────────────
def update_wall_status_logic(symbol, ts_ms, cur_sec, elapsed_3m, elapsed_5m):
    """
    Stand-alone physics engine that can be triggered by ticks OR heartbeat.
    Decoupling this ensures 3m/5m verdicts are NEVER missed due to low volume.
    """
    try:
        with state_lock:
            # 🧪 1. L2 DOM METRICS
            l2_metrics = calculate_order_book_metrics(symbol)
            dom_imbalance = l2_metrics.get("imbalance", 0.0)
            
            history = list(tick_history[symbol])
            if len(history) < 20: return

            # Initialize Cache
            if "wall" not in live_l2_cache[symbol]:
                live_l2_cache[symbol]["wall"] = {
                    "1min": {"size": "SCANNING", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "action": "NONE"},
                    "3min": {"size": "SCANNING", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "action": "NONE"},
                    "5min": {"size": "SCANNING", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "action": "NONE"},
                    "victory_data": {
                        "PUMP": {"1min": "SCANNING", "3min": "SCANNING", "5min": "SCANNING", "1min_val": 0, "3min_val": 0, "5min_val": 0},
                        "DUMP": {"1min": "SCANNING", "3min": "SCANNING", "5min": "SCANNING", "1min_val": 0, "3min_val": 0, "5min_val": 0},
                        "speed": 0, "speed_label": "🐢 STEADY"
                    }
                }
            
            v_cache = live_l2_cache[symbol]["wall"]["victory_data"]
            
            for tf in ["1min", "3min", "5min"]:
                try:
                    # 🕒 Timer Logic
                    tf_m = 1 if tf == "1min" else 3 if tf == "3min" else 5
                    elapsed = cur_sec if tf == "1min" else (elapsed_3m if tf == "3min" else elapsed_5m)
                    pct = (elapsed / (tf_m * 60.0)) * 100.0
                    
                    is_preliminary = pct >= 80.0
                    is_final_lock = pct >= 98.0
                    signal_phase = "FINAL LOCK" if is_final_lock else ("PRELIMINARY" if is_preliminary else "BUILDING")
                    
                    # Window Selection
                    tick_len = 60 if tf == "1min" else 180 if tf == "3min" else 300
                    window = history[-tick_len:]
                    if len(window) < 10: continue
                    
                    # 🔱 PHYSICS CALCULATIONS
                    p_start, p_end = window[0][0], window[-1][0]
                    p_high, p_low = max(t[0] for t in window), min(t[0] for t in window)
                    total_range = (p_high - p_low) * 100000.0
                    
                    # Energy Flow
                    up_e = sum(max(0, (window[i][0]-window[i-1][0])*100000.0) for i in range(1, len(window)))
                    dn_e = sum(abs(min(0, (window[i][0]-window[i-1][0])*100000.0)) for i in range(1, len(window)))
                    total_e = up_e + dn_e + 1e-6
                    conviction = abs(up_e - dn_e) / total_e
                    
                    # V21 Explosion Hunter
                    compression = (len(window) / (total_range + 0.5)) * 10.0
                    is_impulse = conviction > 0.6
                    is_breaking = compression > 85.0 and is_impulse
                    
                    # Prediction Logic
                    price_dir = 1 if up_e > dn_e else -1
                    predicted_pips = round((total_e * 0.5) * (conviction + 0.3) if is_breaking else 8.5, 1)
                    
                    final_label = "🚀 MEGA BREAKOUT" if is_breaking else ("🔥 STRONG TREND" if is_impulse else "⚖️ SIDEWAYS")
                    if is_preliminary or is_final_lock:
                        final_label = f"🎯 {final_label} | {predicted_pips} PIPS"

                    # 🔱 V24 MASTER SYNC BROADCAST
                    visual = {
                        "body": int(95 if is_breaking else 65 if is_impulse else 30),
                        "top": 5, "bot": 5, "color": "green" if price_dir > 0 else "red",
                        "pip_target": float(predicted_pips),
                        "signal_phase": str(signal_phase),
                        "prediction_label": str(final_label),
                        "is_breaking": bool(is_breaking)
                    }
                    
                    v_cache[f"{tf}_visual"] = visual
                    v_cache[f"{tf}_target_candle"] = str(final_label)
                    v_cache[f"{tf}_signal_phase"] = str(signal_phase)
                    
                    status_label = "🏆 LOCKED" if is_final_lock else ("🟡 PRELIM" if is_preliminary else "BUILDING")
                    v_cache["PUMP"][tf] = status_label if price_dir > 0 else "SCANNING"
                    v_cache["DUMP"][tf] = status_label if price_dir < 0 else "SCANNING"
                    v_cache["PUMP"][f"{tf}_val"] = float(round((up_e/total_e)*100, 0))
                    v_cache["DUMP"][f"{tf}_val"] = float(round((dn_e/total_e)*100, 0))
                    
                except Exception as e:
                    print(f"  ⚠️ TF Engine Error: {e}")

    except Exception as e:
        print(f"  ⚠️ Global Physics Error: {e}")
