import numpy as np
from fmcc import *
T,N,L,p=100,2000,16,0.05
X,v,wo=make_data(T,N,L,p,np.random.default_rng(909))
eta=0.04; eps=1e-3
print('Dense system, eta=0.04 fixed. kappa_bar(alpha)=mean_i (|w_o,i|+eps)^(1-alpha); mu_eff=eta*kappa_bar')
print(f"{'alpha':>6} {'kappa_bar':>9} {'mu_eff':>7} | {'F-MCC ss':>9} {'it(-25dB)':>9} | {'MCC(mu_eff) ss':>14} {'it(-25dB)':>9}")
rows=[]
for a in (1.0,0.95,0.85,0.7,0.5):
    kb=np.mean((np.abs(wo)+eps)**(1-a)); mu_eff=eta*kb
    m1,_=run('fmcc',X,v,wo,mu=eta,alpha=a,eps=eps); c1=db(m1)
    m2,_=run('mcc',X,v,wo,mu=mu_eff); c2=db(m2)
    rows.append((a,kb,mu_eff,ss_msd(c1),iters_target(c1,-25),ss_msd(c2),iters_target(c2,-25)))
    print(f'{a:6.2f} {kb:9.3f} {mu_eff:7.4f} | {ss_msd(c1):9.2f} {iters_target(c1,-25):9} | {ss_msd(c2):14.2f} {iters_target(c2,-25):9}')
np.save('theory_rows.npy',np.array(rows,dtype=float))
# start-up penalty: w(0)=0 gives D=eps^(1-alpha) on every tap
print('\nStart-up gain eps^(1-alpha) at w(0)=0:', {a:round(eps**(1-a),3) for a in (0.95,0.85,0.7,0.5)})
