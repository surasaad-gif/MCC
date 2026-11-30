import numpy as np, pickle
from harness import *
T,N,L,p,S=40,5000,64,0.05,6
def mk(seed):
    rng=np.random.default_rng(seed); wo=np.zeros((T,L))
    for t in range(T):
        idx=rng.choice(L,S,replace=False); wo[t,idx]=rng.standard_normal(S)
    wo/=np.linalg.norm(wo,axis=1,keepdims=True)
    return make_data(T,N,L,p,rng,wo=wo)
Xa,va,woa=mk(301); Xb,vb,wob=mk(302)
mus=np.geomspace(0.0007,0.25,20)
cps=[300,600,1000,2000,4999]
fams=['MCC','F-MCC (alpha=0.85, eps=1e-3 fixed)','F-MCC (alpha, eps tuned)','IP-MCC']
out=tune_and_eval(fams,mus,(Xa,va,woa,Xb,vb,wob),cps)
print('SPARSE system (L=64, 6 active taps): best attainable MSD (dB) at iteration n (tuned on A, evaluated on B)')
show(out,cps)
pickle.dump(out,open('sparse_env.pkl','wb'))
for n in (600,2000): print(n, out['F-MCC (alpha, eps tuned)'][n][1])
