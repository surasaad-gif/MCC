import numpy as np, pickle
from harness import *
import harness
T,N,L,p=100,2000,16,0.05
mk=lambda seed: make_data(T,N,L,p,np.random.default_rng(seed))
Xa,va,woa=mk(101); Xb,vb,wob=mk(202)
# sanity: reproduce paper's GL-FMCC rows (mu=0.085 and mu=0.3, alpha=0.85)
X,v,wo=make_data(100,2000,16,0.05,np.random.default_rng(5))
for mu in (0.085,0.3):
    m,_=run('glfmcc',X,v,wo,mu=mu,alpha=0.85,Ngl=5); c=db(m); print(f'GL-FMCC mu={mu}: ss={ss_msd(c):.2f} dB, iters(paper metric)={iters_paper(c)}  (paper: mu=.085 -> -32.79/1446 ; mu=.3 -> -10.06/~262)')
_old=harness.make_cfgs
def mc(family,mus):
    if family=='GL-FMCC': return [('glfmcc',dict(mu=m,alpha=0.85,Ngl=5)) for m in mus]
    return _old(family,mus)
harness.make_cfgs=mc
mus=np.geomspace(0.003,4.0,26)
cps=[100,150,200,300,500,1000,1999]
out=harness.tune_and_eval(['GL-FMCC'],mus,(Xa,va,woa,Xb,vb,wob),cps)
harness.show(out,cps)
old=pickle.load(open('dense_env.pkl','rb')); old.update(out); pickle.dump(old,open('dense_env.pkl','wb'))
print({n:round(float(out['GL-FMCC'][n][1]['mu']),3) for n in cps})
