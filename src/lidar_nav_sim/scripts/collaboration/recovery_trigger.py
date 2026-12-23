#!/usr/bin/env python3
"""Prefix-only convergence detector; accepts no reference/ground-truth fields."""
from dataclasses import dataclass,asdict
import numpy as np

@dataclass(frozen=True)
class TriggerConfig:
    window_seconds:float=.5
    healthy_frames:int=5
    min_effective_cumulative_mps:float=.03
    min_effective_peak_update_mps:float=.01
    min_extra_position_correction_m:float=.1
    absolute_rate_limit_mps2:float=.003
    relative_rate_limit_per_s:float=.05
    absolute_increment_rms_limit_mps:float=.001
    relative_increment_rms_limit:float=.01
    absolute_cumulative_range_limit_mps:float=.004
    relative_cumulative_range_limit:float=.04
    consecutive_confirmations:int=3
    maximum_scan_gap_s:float=.15
    maximum_frames:int=60

def find_trigger(stamps,states,valid,gains,dv,dp,T,config=TriggerConfig()):
    """Return first accepted prefix (one-based count), or None; never force at 60.

    A fixed .5s history limits slope, increment RMS and cumulative range.
    Prior nontrivial correction must have appeared; early near-zero plateaus
    cannot arm the detector. Relative tolerances use only prefix magnitudes.
    """
    t=np.asarray(stamps,float);states=np.asarray(states);valid=np.asarray(valid,bool)
    gains=np.asarray(gains,float);dv=np.asarray(dv,float);dp=np.asarray(dp,float)
    if not(len(t)==len(states)==len(valid)==len(gains)==len(dv)==len(dp)):raise ValueError('Length mismatch')
    cumulative=np.cumsum(dv);position=np.cumsum(dp);healthy=0;confirm=0;trace=[];trigger=None
    for i in range(min(len(t),config.maximum_frames)):
        if not np.isfinite([t[i],dv[i],dp[i],*gains[i]]).all()or (i>0 and t[i]<=t[i-1]):raise ValueError('Invalid observed prefix')
        fresh=(i==0 or t[i]-t[i-1]<=config.maximum_scan_gap_s)
        good=bool(valid[i]and states[i]==1 and np.min(gains[i])>=.999999 and fresh)
        healthy=healthy+1 if good else 0
        scale=abs(float(cumulative[i]));extra=.5*T*cumulative[i]-position[i]
        armed=bool(np.max(abs(cumulative[:i+1]))>=config.min_effective_cumulative_mps and np.max(abs(dv[:i+1]))>=config.min_effective_peak_update_mps and abs(extra)>=config.min_extra_position_correction_m)
        start=max(0,int(np.searchsorted(t[:i+1],t[i]-config.window_seconds,side='right'))-1)
        has_window=t[i]-t[start]>=config.window_seconds-.02
        # Need a fully healthy and gap-free observation window, not just a good last frame.
        window_healthy=bool(np.all(valid[start:i+1])and np.all(states[start:i+1]==1)and np.min(gains[start:i+1])>=.999999 and (i==start or np.max(np.diff(t[start:i+1]))<=config.maximum_scan_gap_s))
        rate=abs(float(cumulative[i]-cumulative[start]))/max(float(t[i]-t[start]),1e-9)
        increments=dv[start+1:i+1]
        rms=float(np.sqrt(np.mean(increments**2)))if len(increments)else 0.
        span=float(np.ptp(cumulative[start:i+1]))
        rate_limit=max(config.absolute_rate_limit_mps2,config.relative_rate_limit_per_s*scale)
        rms_limit=max(config.absolute_increment_rms_limit_mps,config.relative_increment_rms_limit*scale)
        span_limit=max(config.absolute_cumulative_range_limit_mps,config.relative_cumulative_range_limit*scale)
        stable=bool(armed and healthy>=config.healthy_frames and has_window and window_healthy and rate<=rate_limit and rms<=rms_limit and span<=span_limit)
        confirm=confirm+1 if stable else 0
        trace.append(dict(frame=i+1,elapsed_s=float(t[i]-t[0]),cumulative_dv_mps=float(cumulative[i]),extra_correction_m=float(extra),armed=armed,healthy_streak=healthy,window_healthy=window_healthy,window_span_s=float(t[i]-t[start]),rate_mps2=rate,rate_limit_mps2=rate_limit,increment_rms_mps=rms,rms_limit_mps=rms_limit,cumulative_range_mps=span,range_limit_mps=span_limit,stable=stable,confirmations=confirm))
        if confirm>=config.consecutive_confirmations:
            trigger=i+1;break
    return trigger,trace
