import numpy as np, pickle, sys, time, warnings; warnings.filterwarnings('ignore')
import cv2, skimage.data as sd
from scipy.ndimage import median_filter, minimum_filter, maximum_filter
from skimage.restoration import denoise_nl_means
import bm3d as bm3d_pkg
from iqa import all_metrics, psnr, ssim

P_IMP, SIG_BG2, SIG_IMP2 = 0.12, 1e-3, 0.25          # same noise protocol as the paper (Section 7)
def load(name):
    if name=='camera': I=sd.camera().astype(float)
    else: I=cv2.imread(f'{name}_gray.png',cv2.IMREAD_GRAYSCALE).astype(float)
    I=(I-I.min())/(I.max()-I.min())
    r=np.round(np.linspace(0,I.shape[0]-1,256)).astype(int); c=np.round(np.linspace(0,I.shape[1]-1,256)).astype(int)
    return I[np.ix_(r,c)]                                 # nearest-neighbour 256x256 (as in the paper's script)
def noisy_batch(I,T,rng):
    V=np.sqrt(SIG_BG2)*rng.standard_normal((T,)+I.shape)+(rng.random((T,)+I.shape)<P_IMP)*np.sqrt(SIG_IMP2)*rng.standard_normal((T,)+I.shape)
    return np.clip(I[None]+V,0,1)

OFFS={'1D-causal':None,
      '2D-causal':[(0,-1),(0,-2),(-1,-2),(-1,-1),(-1,0),(-1,1),(-1,2),(-2,0)],
      '2D-noncausal':[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]}
def regressors(Z,kind,L=8):
    T,H,W=Z.shape
    if kind=='1D-causal':
        f=np.concatenate([np.zeros((T,L)),Z.reshape(T,-1)],1); n=H*W
        return np.stack([f[:,L-k:L-k+n] for k in range(1,L+1)],-1)          # (T,n,L): previous L noisy pixels in raster order
    offs=OFFS[kind]; pad=2
    Zp=np.pad(Z,((0,0),(pad,pad),(pad,pad)),mode='constant' if kind=='2D-causal' else 'reflect')
    return np.stack([Zp[:,pad+dr:pad+dr+H,pad+dc:pad+dc+W].reshape(T,-1) for dr,dc in offs],-1)

def adaptive(Z,kind,algo,mu,sigma=0.3,alpha=0.85,eps=1e-3):
    T,H,W=Z.shape; X=regressors(Z,kind); D=Z.reshape(T,-1); n=D.shape[1]; L=X.shape[2]
    w=np.zeros((T,L)); out=np.empty((T,n))
    for i in range(n):
        x=X[:,i,:]; y=np.einsum('tl,tl->t',w,x); e=D[:,i]-y; out[:,i]=y
        if algo=='lms': w+=(mu*e)[:,None]*x
        else:
            g=np.exp(-e*e/(2*sigma*sigma))
            if algo=='mcc': w+=(mu*g*e)[:,None]*x
            else: w+=(mu*g*e)[:,None]*(x*(np.abs(w)+eps)**(1-alpha))
    return np.clip(out.reshape(T,H,W),0,1)

def amf(z,smax=7):                                       # adaptive median filter (Hwang & Haddad, 1995)
    out=z.copy(); done=np.zeros(z.shape,bool)
    for s in range(3,smax+1,2):
        zmin=minimum_filter(z,s,mode='reflect'); zmax=maximum_filter(z,s,mode='reflect'); zmed=median_filter(z,s,mode='reflect')
        a=(zmed>zmin)&(zmed<zmax)
        keep=(z>zmin)&(z<zmax)
        sel=a&~done; out[sel&keep]=z[sel&keep]; out[sel&~keep]=zmed[sel&~keep]; done|=a
        if s==smax: out[~done]=zmed[~done]
    return out
def med3(z): return median_filter(z,3,mode='reflect')
def nlm(z,h): return np.clip(denoise_nl_means(z,patch_size=5,patch_distance=6,h=h,sigma=h,fast_mode=True),0,1)
def bm3d_(z,s): return np.clip(bm3d_pkg.bm3d(z,sigma_psd=s),0,1)

if __name__=='__main__':
    stage=sys.argv[1]
    MUS=np.geomspace(0.005,0.4,8)
    if stage=='tune':
        I=load('camera'); rng=np.random.default_rng(555); Z=noisy_batch(I,4,rng); best={}
        for kind in OFFS:
            for algo in ('lms','mcc','fmcc'):
                sc=[]
                for mu in MUS:
                    Y=adaptive(Z,kind,algo,mu); sc.append(np.mean([psnr(I,y) for y in Y]))
                sc=np.nan_to_num(np.array(sc),nan=-1e9); best[(kind,algo)]=(MUS[int(np.argmax(sc))],float(sc.max())); print(kind,algo,'best mu=%.4f PSNR=%.2f'%best[(kind,algo)],'grid',np.round(sc,2),flush=True)
        cl={}
        cl['nlm']=max(((np.mean([psnr(I,nlm(z,h)) for z in Z]),h) for h in (0.05,0.1,0.2,0.3,0.45)))
        cl['bm3d']=max(((np.mean([psnr(I,bm3d_(z,s)) for z in Z]),s) for s in (0.1,0.2,0.3)))
        cl['med3']=np.mean([psnr(I,med3(z)) for z in Z]); cl['amf']=np.mean([psnr(I,amf(z)) for z in Z])
        print('classical tuned:',cl,flush=True)
        pickle.dump((best,cl),open('img_tuned.pkl','wb'))
    if stage=='eval':
        best,cl=pickle.load(open('img_tuned.pkl','rb')); T=int(sys.argv[2]); res={}; samples={}
        for name in ('lena','baboon'):
            I=load(name); rng=np.random.default_rng(2024); Z=noisy_batch(I,T,rng); outs={'Noisy':Z}
            for kind in OFFS:
                for algo,lab in (('lms','LMS'),('mcc','MCC'),('fmcc','F-MCC')):
                    t=time.time(); outs[f'{lab} [{kind}]']=adaptive(Z,kind,algo,best[(kind,algo)][0]); print(name,kind,lab,round(time.time()-t,1),flush=True)
            outs['Median 3x3']=np.stack([med3(z) for z in Z]); outs['Adaptive median']=np.stack([amf(z) for z in Z])
            outs['NLM']=np.stack([nlm(z,cl['nlm'][1]) for z in Z]); outs['BM3D']=np.stack([bm3d_(z,cl['bm3d'][1]) for z in Z])
            res[name]={}
            for m,Y in outs.items():
                M=[all_metrics(I,Y[t]) for t in range(T)]
                res[name][m]={k:(float(np.mean([d[k] for d in M])),float(np.std([d[k] for d in M]))) for k in M[0]}
                print(name,m,{k:round(v[0],3) for k,v in res[name][m].items()},flush=True)
            samples[name]=dict(I=I,**{m:Y[0] for m,Y in outs.items()})
            pickle.dump((res,samples),open('img_results.pkl','wb'))
