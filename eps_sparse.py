import numpy as np, pickle
from fmcc import *
T,N,L,p,S=60,6000,64,0.05,6
rng=np.random.default_rng(31415); wo=np.zeros((T,L))
for t in range(T):
    idx=rng.choice(L,S,replace=False); wo[t,idx]=rng.standard_normal(S)
wo/=np.linalg.norm(wo,axis=1,keepdims=True)
X,v,_=make_data(T,N,L,p,rng,wo=wo)
eta,alpha=0.01,0.85
rows=[]
for eps in (1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1.0):
    m,_=run('fmcc',X,v,wo,mu=eta,alpha=alpha,eps=eps); c=db(m)
    rows.append((eps,ss_msd(c,300),iters_target(c,-25))); print(f'eps={eps:.0e} ssMSD={rows[-1][1]:.2f} it(-25dB)={rows[-1][2]}')
m,_=run("mcc",X,v,wo,mu=eta); c=db(m); print(f'MCC mu=0.01: ssMSD={ss_msd(c,300):.2f} it={iters_target(c,-25)}'); rows.append(('MCC',ss_msd(c,300),iters_target(c,-25)))
pickle.dump(rows,open('eps_sparse.pkl','wb'))
