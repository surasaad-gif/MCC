import numpy as np, itertools
from fmcc import *

def smooth_db(msd, w=25):
    c = db(msd); k = np.ones(w)/w
    return np.convolve(np.pad(c,(w//2,w//2),mode='edge'),k,mode='valid')[:len(c)]

def make_cfgs(family, mus):
    cfgs=[]
    if family=='LMS':   cfgs=[('lms',dict(mu=m)) for m in mus]
    if family=='MCC':   cfgs=[('mcc',dict(mu=m)) for m in mus]
    if family=='PMCC (PNLMS gains)': cfgs=[('pmcc',dict(mu=m)) for m in mus]
    if family=='VSS-MCC': cfgs=[('vss',dict(mu=m,ev=ev)) for m in mus for ev in (0.01,0.1,1.0)]
    if family=='IP-MCC':cfgs=[('ipmcc',dict(mu=m,kappa=k)) for m in mus for k in (-0.5,0.0)]
    if family=='F-MCC (alpha=0.85, eps=1e-3 fixed)':
        cfgs=[('fmcc',dict(mu=m,alpha=0.85,eps=1e-3)) for m in mus]
    if family=='F-MCC (alpha, eps tuned)':
        cfgs=[('fmcc',dict(mu=m,alpha=a,eps=e)) for m in mus for a in (0.5,0.7,0.85,0.95) for e in (1e-3,1e-2)]
    return cfgs

def tune_and_eval(families, mus, dsets, checkpoints, sigma=1.0, w=25):
    """dsets=(Xa,va,woa, Xb,vb,wob): A for tuning, B for evaluation. Returns table[family][checkpoint]=(msd_eval_dB,cfg)"""
    Xa,va,woa,Xb,vb,wob = dsets
    out={}
    for fam in families:
        cfgs = make_cfgs(fam, mus)
        curvesA=[]
        for algo,kw in cfgs:
            m,_=run(algo,Xa,va,woa,sigma=sigma,**kw); curvesA.append(smooth_db(m,w))
        A=np.array(curvesA); A[~np.isfinite(A)]=1e9
        out[fam]={}
        for n in checkpoints:
            i=int(np.argmin(A[:,n-1])); algo,kw=cfgs[i]
            m,_=run(algo,Xb,vb,wob,sigma=sigma,**kw)
            out[fam][n]=(smooth_db(m,w)[n-1], dict(algo=algo,**kw))
    return out

def show(out, checkpoints):
    print(f"{'family':40s}"+''.join(f'{"n="+str(n):>10s}' for n in checkpoints))
    for fam,d in out.items(): print(f'{fam:40s}'+''.join(f'{d[n][0]:10.2f}' for n in checkpoints))
