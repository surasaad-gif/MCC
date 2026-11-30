import numpy as np, pickle
from harness import *
T,N,L,p=100,2000,16,0.05
mk=lambda seed: make_data(T,N,L,p,np.random.default_rng(seed))
Xa,va,woa=mk(101); Xb,vb,wob=mk(202)
mus=np.geomspace(0.003,0.12,18)
cps=[100,150,200,300,500,1000,1999]
fams=['MCC','F-MCC (alpha=0.85, eps=1e-3 fixed)','F-MCC (alpha, eps tuned)','IP-MCC']
out=tune_and_eval(fams,mus,(Xa,va,woa,Xb,vb,wob),cps)
print('DENSE system (paper setting L=16): best attainable MSD (dB) at iteration n, tuned on set A, evaluated on independent set B')
show(out,cps)
pickle.dump(out,open('dense_env.pkl','wb'))
for fam in fams[1:3]:
    print(fam,{n:out[fam][n][1] for n in (200,1000)})
