import numpy as np, pickle, sys, time
import harness
from harness import *
FULL=['MCC','F-MCC (alpha=0.85, eps=1e-3 fixed)','F-MCC (alpha, eps tuned)','IP-MCC','PMCC (PNLMS gains)','VSS-MCC']
_old=harness.make_cfgs
LITE=False
def mc(family,mus):
    if LITE:
        if family=='F-MCC (alpha, eps tuned)': return [('fmcc',dict(mu=m,alpha=a,eps=1e-3)) for m in mus for a in (0.5,0.7,0.85)]
        if family=='IP-MCC': return [('ipmcc',dict(mu=m,kappa=0.0)) for m in mus]
    return _old(family,mus)
harness.make_cfgs=mc
def mk_sys(T,N,L,S,seed,**kw):
    rng=np.random.default_rng(seed)
    if S is None: wo=None
    else:
        wo=np.zeros((T,L))
        for t in range(T):
            idx=rng.choice(L,S,replace=False); wo[t,idx]=rng.standard_normal(S)
        wo/=np.linalg.norm(wo,axis=1,keepdims=True)
    return make_data(T,N,L,0.05,rng,wo=wo,**kw)
def scen(name,T,N,L,S,seeds,mus,cps,fams,lite=False,**kw):
    global LITE; LITE=lite; t0=time.time()
    A=mk_sys(T,N,L,S,seeds[0],**kw); B=mk_sys(T,N,L,S,seeds[1],**kw)
    out=tune_and_eval(fams,mus,A+B,cps)
    pickle.dump(out,open(f'extra_{name}.pkl','wb'))
    print(f'== {name} (L={L}, S={S}, T={T}, N={N}) [{time.time()-t0:.0f}s]',flush=True); show(out,cps); sys.stdout.flush()
    return out
which=sys.argv[1]
NEW=['PMCC (PNLMS gains)','VSS-MCC']
if which=='old':          # add PMCC, VSS-MCC to the existing dense / sparse / AEC studies (same seeds & grids)
    import run_aec_data as R
    cps=[100,150,200,300,500,1000,1999]; mus=np.geomspace(0.003,0.12,18)
    A=make_data(100,2000,16,0.05,np.random.default_rng(101)); B=make_data(100,2000,16,0.05,np.random.default_rng(202))
    o=tune_and_eval(NEW,mus,A+B,cps); d=pickle.load(open('dense_env.pkl','rb')); d.update(o); pickle.dump(d,open('dense_env.pkl','wb')); print('dense'); show(o,cps)
    T,N,L,S=40,5000,64,6
    A=mk_sys(T,N,L,S,301); B=mk_sys(T,N,L,S,302)
    # NOTE: the original sparse study drew wo and data from one rng stream per seed -> reproduce exactly
    def mk(seed):
        rng=np.random.default_rng(seed); wo=np.zeros((T,L))
        for t in range(T):
            idx=rng.choice(L,S,replace=False); wo[t,idx]=rng.standard_normal(S)
        wo/=np.linalg.norm(wo,axis=1,keepdims=True); return make_data(T,N,L,0.05,rng,wo=wo)
    cps=[300,600,1000,2000,4999]; mus=np.geomspace(0.0007,0.25,20)
    o=tune_and_eval(NEW,mus,mk(301)+mk(302),cps); d=pickle.load(open('sparse_env.pkl','rb')); d.update(o); pickle.dump(d,open('sparse_env.pkl','wb')); print('sparse'); show(o,cps)
    cps=[500,1000,2000,4000,5999]; mus=np.geomspace(0.0005,0.1,16)
    o=tune_and_eval(NEW,mus,R.mk(401)+R.mk(402),cps); d=pickle.load(open('aec_env.pkl','rb')); d.update(o); pickle.dump(d,open('aec_env.pkl','wb')); print('aec'); show(o,cps)
if which=='noise':
    for nz,kw in (('alpha',dict(noise='alpha',nscale=0.1,nalpha=1.5)),('laplace',dict(noise='laplace',nscale=0.3))):
        scen(f'dense16_{nz}',50,3000,16,None,(601,602),np.geomspace(0.0003,0.2,22),[200,500,1000,2999],['LMS']+FULL,**kw)
        scen(f'sparse64_{nz}',40,5000,64,6,(611,612),np.geomspace(0.0001,0.3,22),[500,1000,2000,4999],['LMS']+FULL,**kw)
if which.startswith('long_'):
    kind,L=which.split('_')[1][:-3] if False else (which.split('_')[1],int(which.split('_')[2]))
    S,N,cps={256:(16,15000,[1000,2500,5000,10000,14999]),512:(32,25000,[2000,5000,10000,20000,24999])}[L]
    mus=np.geomspace(0.005/L,3.0/L,18)
    if kind=='dense': scen(f'dense{L}',10,N,L,None,(701,702),mus,cps,FULL,lite=True)
    else: scen(f'sparse{L}',10,N,L,S,(711,712),mus,cps,FULL,lite=True)
