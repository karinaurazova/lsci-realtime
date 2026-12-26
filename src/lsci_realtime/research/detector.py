"""Local contrast detector shared by both memory models; no flow interpretation."""
from collections import deque
import numpy as np
from .memory import FractionalMemory


class LocalDetector:
    """Detect local K changes relative to a surrounding annulus, causally.

    Three compact target sectors have three corresponding surrounding sectors.
    Windows 1/2/3 compare adjacent nonoverlapping blocks of local log contrast.
    Initial 25 samples estimate a shrunk empirical covariance for each window.
    Scores are empirical, not calibrated physical uncertainty or p-values.
    The threshold is chosen separately on stationary calibration data.
    """
    def __init__(self,threshold=3.,calibration=25,windows=(1,2,3),shrink=.25,floor=.003):
        windows=tuple(windows)
        if (not windows or any(not isinstance(w,(int,np.integer)) or w<1 for w in windows)
                or not isinstance(calibration,(int,np.integer)) or calibration<2*max(windows)):
            raise ValueError('Positive integer windows and enough calibration samples required.')
        if threshold<=0 or calibration<12 or not 0<=shrink<=1 or floor<=0:
            raise ValueError('Invalid detector settings.')
        if not np.isfinite([threshold,shrink,floor]).all():raise ValueError('Finite settings required.')
        self.threshold=threshold;self.calibration=calibration;self.windows=tuple(windows)
        self.shrink=shrink;self.floor=floor;self.previous=None;self.shape=None
        self.history=deque(maxlen=2*max(windows));self.samples=None;self.ready=None
        self.centers=None;self.weights=None;self.scales=None

    def _fit(self,j):
        a=np.asarray(self.samples[j])
        for wi,L in enumerate(self.windows):
            e=np.array([a[n-L+1:n+1].mean(axis=0)-a[n-2*L+1:n-L+1].mean(axis=0)
                        for n in range(2*L-1,len(a))])
            center=np.median(e,axis=0)
            residual=e-center
            sigma=np.maximum(1.4826*np.median(np.abs(residual),axis=0),self.floor)
            residual=np.clip(residual,-4*sigma,4*sigma)
            cov=residual.T@residual/max(len(residual)-1,1)
            diagonal=np.maximum(np.diag(cov),self.floor**2)
            cov=(1-self.shrink)*cov+self.shrink*np.diag(diagonal)+np.eye(3)*self.floor**2
            weight=np.linalg.solve(cov,np.ones(3));weight=np.maximum(weight,0.)
            weight=weight/weight.sum() if weight.sum()>0 else np.ones(3)/3
            self.centers[j,wi]=center;self.weights[j,wi]=weight
            self.scales[j,wi]=np.sqrt(weight@cov@weight)
        self.ready[j]=True

    def push(self,groups,timestamp,reset_reason='',allow_fast=None):
        """groups: patch x 3 x 2 means of target/surrounding K sectors."""
        a=np.asarray(groups,dtype=np.float64)
        if a.ndim!=3 or a.shape[1:]!=(3,2):raise ValueError('Expected patch x 3 x target/surround.')
        if self.shape is not None and a.shape!=self.shape:raise ValueError('Patch count cannot change.')
        ts=float(timestamp)
        if not np.isfinite(ts) or (self.previous is not None and ts<=self.previous):
            raise ValueError('Strictly increasing finite timestamps required.')
        P=len(a);self.shape=a.shape
        if allow_fast is None:allow_fast=np.ones(P,bool)
        allow_fast=np.asarray(allow_fast,dtype=bool)
        if allow_fast.shape!=(P,):raise ValueError('Gate shape mismatch.')
        if self.samples is None:
            self.samples=[[] for _ in range(P)];self.ready=np.zeros(P,bool)
            self.centers=np.zeros((P,len(self.windows),3));self.weights=np.zeros_like(self.centers)
            self.scales=np.ones((P,len(self.windows)))*self.floor
        reset=bool(reset_reason) or (self.previous is not None and ts-self.previous>.06)
        if reset:
            self.history.clear();self.ready[:]=False
            for q in self.samples:q.clear()
        valid=(np.isfinite(a)&(a>0)).all(axis=(1,2))
        contrast=np.full((P,3),np.nan)
        contrast[valid]=np.log(a[valid,:,0])-np.log(a[valid,:,1])
        self.history.append(contrast.copy());h=np.stack(self.history)
        scores=np.zeros((P,len(self.windows)));signs=np.zeros_like(scores)
        # Current sample cannot influence the calibration used to score itself.
        for wi,L in enumerate(self.windows):
            if len(h)<2*L:continue
            e=h[-L:].mean(axis=0)-h[-2*L:-L].mean(axis=0)-self.centers[:,wi]
            finite=np.isfinite(e).all(axis=1)
            scalar=np.sum(self.weights[:,wi]*np.nan_to_num(e),axis=1)
            sign=np.sign(scalar)
            agreement=(np.sign(e)==sign[:,None]).sum(axis=1)
            absolute=np.abs(e);share=np.nan_to_num(absolute.max(axis=1)/(absolute.sum(axis=1)+1e-12))
            supported=(agreement>=2)&(share<=.70)&finite&self.ready&valid&allow_fast&(not reset)
            scores[:,wi]=np.where(supported,np.abs(scalar)/self.scales[:,wi],0.)
            signs[:,wi]=sign
        which=scores.argmax(axis=1);best=scores[np.arange(P),which]
        q=np.clip((best-self.threshold)/1.5,0.,1.)
        mix=.95*q*q*(3-2*q)
        for j in range(P):
            if not valid[j]:
                self.samples[j].clear();self.ready[j]=False
            elif not self.ready[j]:
                self.samples[j].append(contrast[j].copy())
                if len(self.samples[j])==self.calibration:self._fit(j)
        self.previous=ts
        return dict(score=best,mix=mix,reanchor=q>=.9,detected=best>=self.threshold,
                    window=np.array(self.windows)[which],sign=signs[np.arange(P),which],
                    ready=self.ready.copy())


class SharedGateMemory:
    """Both methods consume exactly the same externally computed gate."""
    def __init__(self,order=.5,tau=.08):
        self.base=FractionalMemory(order=order,tau=tau,memory_s=1.)

    def push(self,k,timestamp,gate,reset_reason=''):
        k=np.asarray(k,dtype=np.float64)
        mix=np.asarray(gate['mix'],dtype=float);anchor=np.asarray(gate['reanchor'],bool)
        if (k.ndim!=1 or mix.shape!=k.shape or anchor.shape!=k.shape
                or not np.isfinite(mix).all() or ((mix<0)|(mix>1)).any()):
            raise ValueError('One finite gate in [0,1] and anchor flag per patch required.')
        valid=np.isfinite(k)&(k>0);x=np.full_like(k,np.nan)
        np.log(k,out=x,where=valid)
        slow=self.base.push_log(x,timestamp,reset_reason)
        out=slow+mix*(x-slow);out[~valid]=np.nan
        self.base.states[-1][...]=out
        anchor=anchor&valid
        if anchor.any():
            for state in list(self.base.states)[:-1]:state[anchor]=np.nan
        return np.exp(out)
