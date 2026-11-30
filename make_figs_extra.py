"""Figure 7 (echo cancellation) and Figure 8 (images). Run after run_aec.py and `images.py eval 10`."""
import os; os.makedirs('figs',exist_ok=True)
import numpy as np, pickle, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from fmcc import *; from harness import smooth_db; import run_aec_data as R
plt.rcParams.update({'font.size':9,'font.family':'serif','axes.grid':True,'grid.alpha':.3})
aec=pickle.load(open('aec_env.pkl','rb')); Xb,vb,wob=R.mk(402)
sty={'LMS':('r',':'),'MCC':('b','--'),'F-MCC (alpha=0.85, eps=1e-3 fixed)':('0.4','-'),'F-MCC (alpha, eps tuned)':('k','-'),'IP-MCC':('g','-.'),'PMCC (PNLMS gains)':('tab:orange',':'),'VSS-MCC':('tab:red','-')}
lab={'F-MCC (alpha=0.85, eps=1e-3 fixed)':r'F-MCC ($\alpha$=0.85, $\epsilon$=$10^{-3}$)','F-MCC (alpha, eps tuned)':r'F-MCC ($\alpha$, $\epsilon$ tuned)','IP-MCC':'IP-MCC (proportionate)','PMCC (PNLMS gains)':'PMCC (PNLMS gains)','VSS-MCC':'VSS-MCC'}
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1))
for fam in sty:
    cfg=dict(aec[fam][2000][1]); algo=cfg.pop('algo'); m,_=run(algo,Xb,vb,wob,**cfg); ax[0].plot(smooth_db(m,51),color=sty[fam][0],ls=sty[fam][1],lw=1.3,label=lab.get(fam,fam))
ax[0].set_xlabel('Iteration index $n$'); ax[0].set_ylabel('Normalized misalignment (dB)'); ax[0].set_title('(a) Learning curves (tuned for $n$=2000)',fontsize=9); ax[0].legend(fontsize=7)
cps=sorted(aec['MCC'])
for fam in sty: ax[1].plot(cps,[aec[fam][n][0] for n in cps],color=sty[fam][0],ls=sty[fam][1],marker='o',ms=3.5,lw=1.3,label=lab.get(fam,fam))
ax[1].set_xscale('log'); ax[1].set_xlabel('Iteration index $n$'); ax[1].set_ylabel('Best attainable misalignment (dB)'); ax[1].set_title('(b) Tuned envelope',fontsize=9)
plt.tight_layout(); plt.savefig('figs/fig7_aec.png',dpi=300); plt.close()
res,samp=pickle.load(open('img_results.pkl','rb'))
cols=[('I','Original'),('Noisy','Noisy'),('MCC [2D-noncausal]','MCC (2-D)'),('F-MCC [2D-noncausal]','F-MCC (2-D)'),('Median 3x3','Median 3×3'),('BM3D','BM3D')]
plt.rcParams.update({'font.size':8})
fig,ax=plt.subplots(2,6,figsize=(7.2,3.2))
for r,im in enumerate(('lena','baboon')):
    for c,(k,t) in enumerate(cols):
        ax[r,c].imshow(samp[im][k],cmap='gray',vmin=0,vmax=1); ax[r,c].axis('off')
        ax[r,c].set_title(t if k=='I' else f"{t}\n{res[im][k]['PSNR'][0]:.2f} dB",fontsize=7,pad=3)
fig.subplots_adjust(left=0.005,right=0.995,bottom=0.005,top=0.88,wspace=0.03,hspace=0.28)
plt.savefig('figs/fig8_images.png',dpi=300); plt.close()
