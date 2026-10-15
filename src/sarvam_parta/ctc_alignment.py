"""Small, dependency-light CTC Viterbi forced aligner for frame-level log probabilities."""
from __future__ import annotations
import numpy as np


def viterbi_ctc_forced_align(log_probs: np.ndarray, target_ids: list[int], blank_id: int) -> list[dict]:
    """Align a target token sequence to T x vocab log probabilities.

    Returns one span per target token. Timing is not computed here; spans are frame
    indices [start_frame, end_frame_exclusive) and mean posterior for that token.
    A known transcript is required; this is alignment, not speech recognition.
    """
    lp=np.asarray(log_probs,dtype=np.float32)
    if lp.ndim != 2: raise ValueError("log_probs must have shape [time, vocabulary]")
    T,V=lp.shape; N=len(target_ids)
    if T < 1 or N < 1: raise ValueError("non-empty frames and target token sequence are required")
    if any(int(x)<0 or int(x)>=V for x in target_ids): raise ValueError("target token id outside model vocabulary")
    if any(int(x)==int(blank_id) for x in target_ids): raise ValueError("target sequence must not contain the CTC blank token")
    if N > T: raise ValueError(f"audio is too short for target: {N} target tokens but only {T} frames")

    # Blank-token-expanded CTC state sequence: blank, token, blank, token, ... blank.
    states=np.full((2*N+1,),int(blank_id),dtype=np.int64)
    states[1::2]=np.asarray(target_ids,dtype=np.int64)
    S=len(states)
    dp=np.full((T,S),-np.inf,dtype=np.float32)
    back=np.zeros((T,S),dtype=np.uint8)  # previous-state delta: 0, 1, or 2
    dp[0,0]=lp[0,blank_id]
    dp[0,1]=lp[0,target_ids[0]]
    for t in range(1,T):
        prev=dp[t-1]
        for s in range(S):
            best=float(prev[s]); delta=0
            if s>0 and prev[s-1]>best:
                best=float(prev[s-1]); delta=1
            if s>1 and states[s] != blank_id and states[s] != states[s-2] and prev[s-2]>best:
                best=float(prev[s-2]); delta=2
            dp[t,s]=best+lp[t,states[s]]
            back[t,s]=delta
    end_candidates=[S-1,S-2]
    state=max(end_candidates,key=lambda s:float(dp[T-1,s]))
    if not np.isfinite(dp[T-1,state]): raise ValueError("transcript could not be aligned to the acoustic frames")
    path=np.zeros(T,dtype=np.int64); path[T-1]=state
    for t in range(T-1,0,-1):
        state=int(state)-int(back[t,int(state)])
        if state<0: raise ValueError("invalid CTC backtrace; check transcript and acoustic model")
        path[t-1]=state
    spans=[]
    for j,token_id in enumerate(target_ids):
        frames=np.flatnonzero(path==(2*j+1))
        if len(frames)==0:
            raise ValueError(f"target token position {j} received no aligned frames")
        probs=np.exp(np.clip(lp[frames,int(token_id)],-80,0))
        spans.append({"token_index":j,"token_id":int(token_id),"start_frame":int(frames[0]),"end_frame_exclusive":int(frames[-1]+1),"mean_token_posterior":float(np.mean(probs))})
    return spans
