#!/usr/bin/env python3
"""Truth-free, offline recovery backtrace; all vectors are in camera_init.

pre/post must be the prediction/posterior of the SAME scan. Corrections are
additive position offsets, not estimates of the signed estimate-minus-truth error.
"""
import numpy as np

def detect_episodes(stamps,states,valid,weak_directions,min_weak_frames=10):
    stamps=np.asarray(stamps,float);states=np.asarray(states);valid=np.asarray(valid,bool)
    directions=np.asarray(weak_directions,float);episodes=[];rejected=[];i=0
    if np.any(np.diff(stamps)<=0):raise ValueError('Non-monotonic scan stamps')
    while i<len(stamps):
        if states[i]!=2 or not valid[i]:i+=1;continue
        start=i
        while i<len(stamps) and states[i]==2 and valid[i]:i+=1
        if i-start<min_weak_frames:
            rejected.append(dict(start=start,reason='short weak segment'));continue
        if i==len(stamps) or not valid[i] or states[i]not in (1,3):
            rejected.append(dict(start=start,reason='no valid recovery immediately after weak segment'));continue
        ds=directions[start:i];norms=np.linalg.norm(ds,axis=1)
        if not np.all(np.isfinite(ds))or np.any(norms<1e-8):raise ValueError('Invalid weak direction')
        ds=ds/norms[:,None]
        # Outer products remove arbitrary eigenvector signs. No known corridor axis.
        _,basis=np.linalg.eigh(np.einsum('ni,nj->ij',ds,ds)/len(ds));u=basis[:,-1]
        if u[np.argmax(abs(u))]<0:u=-u
        angles=np.degrees(np.arccos(np.clip(abs(ds@u),0,1)))
        episodes.append(dict(start=start,recovery=i,T=float(stamps[i]-stamps[start]),direction=u.tolist(),weak_frames=i-start,max_direction_change_deg=float(angles.max())))
    return episodes,rejected

def backtrace(T,direction,pre_velocity,post_velocity,pre_position,post_position):
    """Same-scan measurement increments only; never adjacent-time differences."""
    u=np.asarray(direction,float);u=u/np.linalg.norm(u)
    arrays=[np.asarray(a,float)for a in [pre_velocity,post_velocity,pre_position,post_position]]
    if any(a.ndim!=2 or a.shape[1]!=3 or a.shape!=arrays[0].shape for a in arrays):raise ValueError('Expected equal N x 3 arrays')
    if not all(np.isfinite(a).all()for a in arrays)or not np.isfinite(T)or T<=0:raise ValueError('Invalid state or duration')
    vpre,vpost,ppre,ppost=arrays
    dv=float(((vpost-vpre)@u).sum());already=float(((ppost-ppre)@u).sum())
    theoretical=.5*T*dv;extra=theoretical-already
    return dict(delta_v_mps=dv,implied_acceleration_error_mps2=-dv/T,
                theoretical_position_correction_m=theoretical,
                theoretical_signed_drift_m=-theoretical,
                already_applied_position_correction_m=already,
                extra_position_correction_m=extra,
                correction_vector=(u*extra).tolist())
