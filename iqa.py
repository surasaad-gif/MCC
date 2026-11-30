"""Image quality metrics: PSNR, SSIM, MS-SSIM, FSIM (full-reference); NIQE, BRISQUE (no-reference)."""
import numpy as np, warnings; warnings.filterwarnings('ignore')
import scipy, scipy.misc
from scipy.ndimage import convolve
from skimage.transform import rescale
for a,t in (('float',float),('int',int),('bool',bool),('object',object),('complex',complex)):
    if not hasattr(np,a): setattr(np,a,t)
def _imresize(arr, size, interp='bicubic', mode=None):
    s = size if isinstance(size,(int,float)) else None
    out = rescale(np.asarray(arr,float), s, order=3, anti_aliasing=True, preserve_range=True)
    return out
scipy.misc.imresize = _imresize
import skvideo.measure as skm
from image_similarity_measures.quality_metrics import fsim as _fsim
from brisque import BRISQUE
_br = BRISQUE(url=False)
def _scale_features(features, self=_br):
    f = np.array([float(np.ravel(v)[0]) for v in features], dtype=np.float64)
    mn = np.array([float(np.ravel(v)[0]) for v in self.scale_params['min_']], dtype=np.float64)
    mx = np.array([float(np.ravel(v)[0]) for v in self.scale_params['max_']], dtype=np.float64)
    return -1 + (2.0/(mx-mn)*(f-mn))
_br.scale_features = _scale_features

def psnr(x,y): return 10*np.log10(1/np.mean((x-y)**2))

def _gauss(sz=11,s=1.5):
    h=(sz-1)/2; X,Y=np.meshgrid(np.arange(-h,h+1),np.arange(-h,h+1)); w=np.exp(-(X**2+Y**2)/(2*s*s)); return w/w.sum()
_W=_gauss()
def _conv(a): 
    from scipy.signal import fftconvolve
    return fftconvolve(a,_W,mode='valid')
def _ssim_cs(x,y,L=1.0):
    C1,C2=(0.01*L)**2,(0.03*L)**2
    mx,my=_conv(x),_conv(y); sxx=_conv(x*x)-mx*mx; syy=_conv(y*y)-my*my; sxy=_conv(x*y)-mx*my
    cs=(2*sxy+C2)/(sxx+syy+C2); lum=(2*mx*my+C1)/(mx*mx+my*my+C1)
    return lum.mean(), cs.mean(), (lum*cs).mean()
def ssim(x,y): return _ssim_cs(x,y)[2]
def ms_ssim(x,y):
    wts=[0.0448,0.2856,0.3001,0.2363,0.1333]; mcs=[]
    for i in range(5):
        l,cs,s=_ssim_cs(x,y)
        if i<4:
            mcs.append(max(cs,1e-6))
            x=0.25*(x[0::2,0::2]+x[1::2,0::2]+x[0::2,1::2]+x[1::2,1::2]); y=0.25*(y[0::2,0::2]+y[1::2,0::2]+y[0::2,1::2]+y[1::2,1::2])
        else: lumL=max(l,1e-6); csL=max(cs,1e-6)
    v=np.prod([m**w for m,w in zip(mcs,wts[:4])])*(lumL**wts[4])*(csL**wts[4]); return v
def fsim(x,y):
    a=(np.clip(x,0,1)*255).astype(np.uint8)[...,None]; b=(np.clip(y,0,1)*255).astype(np.uint8)[...,None]
    return float(_fsim(a,b))
def niqe(y): return float(np.ravel(skm.niqe(np.clip(y,0,1)[None,:,:]*255))[0])
def brisque(y):
    g=(np.clip(y,0,1)*255).astype(np.uint8); return float(_br.score(img=np.stack([g,g,g],-1)))
def all_metrics(ref,y):
    return dict(PSNR=psnr(ref,y),SSIM=ssim(ref,y),MSSSIM=ms_ssim(ref,y),FSIM=fsim(ref,y),NIQE=niqe(y),BRISQUE=brisque(y))
