import numpy as np, pickle
from harness import *
T,N,L,p=20,6000,128,0.05
delay,tau=16,20.0
def mk(seed):
    rng=np.random.default_rng(seed); wo=np.zeros((T,L))
    k=np.arange(L)
    for t in range(T):
        h=rng.standard_normal(L)*np.exp(-(k-delay)/tau); h[:delay]=0.0   # direct-path delay + exponentially decaying reverberant tail
        wo[t]=h/np.linalg.norm(h)
    return make_data(T,N,L,p,rng,wo=wo,ar=0.8)
Xa,va,woa=mk(401); Xb,vb,wob=mk(402)
mus=np.geomspace(0.0005,0.1,16)
cps=[500,1000,2000,4000,5999]
fams=['LMS','MCC','F-MCC (alpha=0.85, eps=1e-3 fixed)','F-MCC (alpha, eps tuned)','IP-MCC']
out=tune_and_eval(fams,mus,(Xa,va,woa,Xb,vb,wob),cps)
print('ACOUSTIC ECHO CANCELLATION (simulated RIR, L=128, AR(1) a=0.8 input): MSD (dB) at iteration n')
show(out,cps)
# ERLE on eval set with the chosen configs at final checkpoint 2000 and 5999
print('\nERLE (dB) averaged over the last 500 samples, configs chosen for n=2000 and n=5999:')
for n in (2000,5999):
    for fam in fams:
        cfg=dict(out[fam][n][1]); algo=cfg.pop('algo')
        m,e,ec=run(algo,Xb,vb,wob,full=True,**cfg)
        lo=max(0,n-500); er=10*np.log10(ec[lo:n].mean()/e[lo:n].mean())
        print(f'  n={n:5d} {fam:40s} ERLE={er:6.2f} dB  cfg={ {k:(round(float(v),4) if not isinstance(v,str) else v) for k,v in cfg.items()} }')
pickle.dump(out,open('aec_env.pkl','wb'))
