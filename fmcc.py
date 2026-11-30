"""Batched (over Monte-Carlo trials) NumPy implementation of LMS / MCC / F-MCC / IP-MCC
   used to re-run the experiments of the F-MCC paper."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def make_data(T, N, L, p, rng, sig_bg2=1e-3, sig_imp2=100.0, wo=None, ar=None, sparse=None, tail=None, noise='bg', nscale=None, nalpha=1.5):
    """Return regressor view X (T,N,L), noise v (T,N), true weights wo (T,L)."""
    if wo is None:
        wo = rng.standard_normal((T, L)); wo /= np.linalg.norm(wo, axis=1, keepdims=True)
    u = rng.standard_normal((T, N))
    if ar is not None:                      # coloured input  u_n = a u_{n-1} + sqrt(1-a^2) z_n
        a = ar; z = u*np.sqrt(1-a*a); u = np.empty_like(z); u[:,0]=rng.standard_normal(T)
        for n in range(1,N): u[:,n]=a*u[:,n-1]+z[:,n]
    ub = np.concatenate([np.zeros((T, L-1)), u], axis=1)
    X = sliding_window_view(ub, L, axis=1)[:, :, ::-1]          # (T,N,L), x_n=[u_n,...,u_{n-L+1}]
    if noise == 'bg':
        b = rng.random((T, N)) < p
        v = np.sqrt(sig_bg2)*rng.standard_normal((T, N)) + b*np.sqrt(sig_imp2)*rng.standard_normal((T, N))
    elif noise == 'laplace':
        v = rng.laplace(0.0, nscale, (T, N))
    elif noise == 'alpha':          # symmetric alpha-stable, characteristic exponent nalpha, dispersion nscale
        from scipy.stats import levy_stable
        v = levy_stable.rvs(nalpha, 0.0, loc=0.0, scale=nscale, size=(T, N), random_state=rng)
    return X, v, wo

def run(algo, X, v, wo, **kw):
    """algo in {'lms','mcc','fmcc','ipmcc'}. Returns MSD(n) (linear, mean over trials) and ERLE-type excess error."""
    T, N, L = X.shape
    w = np.zeros((T, L)); msd = np.empty(N); exc = np.empty(N); ech = np.empty(N)
    mu = kw.get('mu', 0.02); sig = kw.get('sigma', 1.0)
    alpha = kw.get('alpha', 0.85); eps = kw.get('eps', 1e-3); kappa = kw.get('kappa', 0.0)
    pw = 1.0-alpha
    if algo=='vss': mun=np.full(T,mu)
    if algo=='glfmcc':
        Ngl=kw.get('Ngl',5); c=np.zeros(Ngl+1); c[0]=1.0
        for j in range(1,Ngl+1):
            num=1.0
            for k in range(j): num*= (alpha-k)
            c[j]=((-1)**j)*num/__import__('math').factorial(j)
        gbuf=np.zeros((T,L,Ngl+1))
    for n in range(N):
        x = X[:, n, :]
        y = np.einsum('tl,tl->t', w, x)
        d = np.einsum('tl,tl->t', wo, x) + v[:, n]
        e = d - y
        if algo == 'lms':
            w += mu*e[:, None]*x
        else:
            g = np.exp(-e*e/(2*sig*sig))
            if algo == 'pmcc':     # PNLMS-type gains (Duttweiler): gamma_i=max(rho*max(delta_p,max|w|),|w_i|), mean gain = 1
                aw=np.abs(w); gam=np.maximum(0.01*np.maximum(0.01,aw.max(1,keepdims=True)),aw); gain=gam/gam.mean(1,keepdims=True)
                w += (mu*g*e)[:, None]*(gain*x)
            elif algo == 'vss':    # Kwong-Johnston-type variable step size driven by the correntropy-weighted error
                ev=kw.get('ev',0.1); a_v=0.97
                mun=np.clip(a_v*mun+(1-a_v)*mu*np.minimum(1.0,(g*e)**2/ev),mu/50.0,mu)
                w += (mun*g*e)[:, None]*x
            elif algo == 'glfmcc':
                gbuf=np.concatenate([(g*e)[:,None,None]*x[:,:,None],gbuf[:,:,:-1]],axis=2)
                w += mu*(gbuf@c)
            elif algo == 'mcc':
                w += (mu*g*e)[:, None]*x
            elif algo == 'fmcc':
                w += (mu*g*e)[:, None]*(x*(np.abs(w)+eps)**pw)
            elif algo == 'ipmcc':   # improved-proportionate gains (Benesty-Gay), mean gain = 1
                gain = 0.5*(1-kappa) + 0.5*(1+kappa)*L*np.abs(w)/(np.abs(w).sum(1, keepdims=True)+1e-6)
                w += (mu*g*e)[:, None]*(gain*x)
        dw = wo - w
        msd[n] = np.einsum('tl,tl->t', dw, dw).mean()
        exc[n] = np.einsum('tl,tl->t', dw, x).__pow__(2).mean()    # residual-echo power
        ech[n] = np.einsum('tl,tl->t', wo, x).__pow__(2).mean()    # true echo power
    if kw.get('full'): return msd, exc, ech
    return msd, exc

def db(a): return 10*np.log10(a)

def ss_msd(curve_db, k=200): return curve_db[-k:].mean()

def iters_paper(curve_db, k=200):
    """paper's metric: first n with MSD <= own steady state + 3 dB"""
    ss = ss_msd(curve_db, k); idx = np.nonzero(curve_db <= ss+3)[0]
    return int(idx[0])+1 if len(idx) else np.nan

def iters_target(curve_db, target):
    """first n after which the curve stays below the target level (robust to noise)"""
    above = np.nonzero(curve_db > target)[0]
    if len(above) == 0: return 1
    if above[-1] == len(curve_db)-1: return np.nan
    return int(above[-1])+2
