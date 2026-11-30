import numpy as np, pickle, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from fmcc import *; from harness import smooth_db
plt.rcParams.update({'font.size':9,'font.family':'serif','axes.grid':True,'grid.alpha':.3})
sty={'LMS':('r',':','^'),'MCC':('b','--','s'),'F-MCC (alpha=0.85, eps=1e-3 fixed)':('0.35','-','o'),'F-MCC (alpha, eps tuned)':('k','-','D'),'IP-MCC':('g','-.','v'),'GL-FMCC':('m','-.','x'),'PMCC (PNLMS gains)':('tab:orange',':','^'),'VSS-MCC':('tab:red','-','*')}
lab={'F-MCC (alpha=0.85, eps=1e-3 fixed)':r'F-MCC ($\alpha$=0.85, $\epsilon$=$10^{-3}$)','F-MCC (alpha, eps tuned)':r'F-MCC ($\alpha$, $\epsilon$ tuned)','IP-MCC':'IP-MCC (proportionate)','PMCC (PNLMS gains)':'PMCC (PNLMS gains)','VSS-MCC':'VSS-MCC'}
def panel(ax,env,title,skip=()):
    for fam,d in env.items():
        if fam in skip: continue
        ns=sorted(d); c,ls,mk=sty[fam]; ax.plot(ns,[d[n][0] for n in ns],color=c,ls=ls,marker=mk,ms=4,lw=1.3,label=lab.get(fam,fam))
    ax.set_xscale('log'); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ns0=sorted(next(iter(env.values()))); ax.set_xticks(ns0[::2] if len(ns0)>5 else ns0); ax.set_xticklabels([str(n) for n in (ns0[::2] if len(ns0)>5 else ns0)]); ax.set_xlabel('Iteration index $n$'); ax.set_ylabel('Best attainable MSD (dB)'); ax.set_title(title,fontsize=9)
dense=pickle.load(open('dense_env.pkl','rb')); sparse=pickle.load(open('sparse_env.pkl','rb'))
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1))
panel(ax[0],dense,'(a) Dense system ($L$=16)'); panel(ax[1],sparse,'(b) Sparse system ($L$=64, 6 active taps)')
ax[0].set_ylim(-45,-5); ax[0].legend(fontsize=7,loc='upper right'); plt.tight_layout(); plt.savefig('figs/fig6_envelope.png',dpi=300); plt.close()
