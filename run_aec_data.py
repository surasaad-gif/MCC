import numpy as np
T,N,L,p=20,6000,128,0.05
delay,tau=16,20.0
def mk(seed):
    from fmcc import make_data
    rng=np.random.default_rng(seed); wo=np.zeros((T,L)); k=np.arange(L)
    for t in range(T):
        h=rng.standard_normal(L)*np.exp(-(k-delay)/tau); h[:delay]=0.0; wo[t]=h/np.linalg.norm(h)
    return make_data(T,N,L,p,rng,wo=wo,ar=0.8)
