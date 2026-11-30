import numpy as np, pickle
from harness import *
T,N,L,p=30,3000,64,0.05
res={}
for S in (2,6,16,32,64):
    def mk(seed):
        rng=np.random.default_rng(seed); wo=np.zeros((T,L))
        for t in range(T):
            idx=rng.choice(L,S,replace=False); wo[t,idx]=rng.standard_normal(S)
        wo/=np.linalg.norm(wo,axis=1,keepdims=True); return make_data(T,N,L,p,rng,wo=wo)
    Xa,va,woa=mk(1000+S); Xb,vb,wob=mk(2000+S)
    mus=np.geomspace(0.0007,0.25,16); cps=[500,1000,2999]
    out=tune_and_eval(['MCC','F-MCC (alpha=0.85, eps=1e-3 fixed)','F-MCC (alpha, eps tuned)','IP-MCC'],mus,(Xa,va,woa,Xb,vb,wob),cps)
    res[S]={f:{n:out[f][n][0] for n in cps} for f in out}
    print(S,{f[:14]:{n:round(v,2) for n,v in d.items()} for f,d in res[S].items()},flush=True)
pickle.dump(res,open('sparsity_sweep.pkl','wb'))
