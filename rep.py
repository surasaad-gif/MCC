import numpy as np, time
from fmcc import *
rng=np.random.default_rng(0)
t=time.time()
X,v,wo=make_data(100,2000,16,0.05,rng)
for name,algo,kw in [('LMS','lms',dict(mu=0.01)),('MCC','mcc',dict(mu=0.02)),('F-MCC','fmcc',dict(mu=0.04,alpha=0.85)),('MCC mu=.04 (=alpha 1)','mcc',dict(mu=0.04))]:
    m,_=run(algo,X,v,wo,**kw); c=db(m)
    print(f'{name:24s} ssMSD={ss_msd(c):7.2f} dB  iters(paper metric)={iters_paper(c)}  iters to -25dB={iters_target(c,-25)}')
print('time',time.time()-t)
