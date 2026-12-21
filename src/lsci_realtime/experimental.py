"""Experimental change-aware preview; no physiological novelty/accuracy claim."""
from __future__ import annotations

import cv2
import numpy as np

from .stream import FilterResult


class ChangeAwareEMA:
    """Smooth quiet log-K, pass spatially supported changes at the current time.

    A robust temporal residual scale sets the change threshold. It is an image
    statistic, not calibrated measurement uncertainty. Coherent changes need
    at least three supported samples in a 3x3 neighbourhood; isolated changes,
    weak events and moving anatomy can still be suppressed or misclassified.
    QC resets prevent historical mixing but do not correct the current frame.
    This is an opt-in preview. The current analytical K is always separate.
    """
    def __init__(self,fps=25.,alpha=.25,initial_sigma=.03,noise_floor=.002,
                 noise_rate=.05,change_z=3.,coherence=.65,max_point_share=.45):
        values=[fps,alpha,initial_sigma,noise_floor,noise_rate,change_z,coherence,max_point_share]
        if (not all(np.isfinite(v) for v in values) or fps<=0 or not 0<alpha<=1
                or not 0<noise_floor<=initial_sigma or not 0<noise_rate<=1
                or change_z<=0 or not 0<=coherence<=1 or not 0<max_point_share<=1):
            raise ValueError('Invalid adaptive preview settings.')
        self.dt=1./fps;self.alpha=alpha;self.initial_variance=initial_sigma**2
        self.floor_variance=noise_floor**2;self.noise_rate=noise_rate
        self.change_z=change_z;self.coherence=coherence
        self.max_point_share=max_point_share
        self.previous=None;self._estimate=None;self._raw_previous=None;self._variance=None
        self._start=None;self._frames=0;self.last_change_fraction=0.
        self._changes=None

    @staticmethod
    def _sum(a):
        return cv2.boxFilter(a.astype(np.float32),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)

    def push(self,k,timestamp,reset_reason=''):
        ts=float(timestamp);k=np.asarray(k,dtype=np.float32)
        if not np.isfinite(ts) or (self.previous is not None and ts<=self.previous):
            raise ValueError('Finite, strictly increasing timestamps required.')
        if self._estimate is not None and k.shape!=self._estimate.shape:
            raise ValueError('Map shape cannot change within a stream.')
        if self.previous is not None and ts-self.previous>1.5*self.dt:
            reset_reason=';'.join(dict.fromkeys(filter(None,['timestamp_gap',*reset_reason.split(';')])))
        valid=np.isfinite(k)&(k>0)
        z=np.full_like(k,np.nan);np.log(k,out=z,where=valid);z*=-1
        if self._estimate is None or reset_reason:
            self._estimate=z.copy();self._raw_previous=z.copy()
            self._variance=np.full_like(k,self.initial_variance)
            self._start=ts;self._frames=1;self.previous=ts;self.last_change_fraction=0.
            self._changes=np.zeros(k.shape,bool)
            out=k.copy();out[~valid]=np.nan
            return FilterResult(out,1,0.,reset_reason)
        common=valid&np.isfinite(self._estimate)&np.isfinite(self._raw_previous)
        d=np.where(common,z-self._estimate,0.)
        sigma=np.sqrt(np.maximum(self._variance,self.floor_variance))
        count=self._sum(common)
        signed=self._sum(d);absolute=self._sum(np.abs(d))
        sum_variance=self._sum(np.where(common,self._variance,0.))
        local_z=np.abs(signed)/np.sqrt(np.maximum(sum_variance,self.floor_variance))
        coherence=np.abs(signed)/(absolute+1e-8)
        positive=self._sum(common&(d>1.5*sigma));negative=self._sum(common&(d<-1.5*sigma))
        support=np.where(d>=0,positive,negative)
        changed=(common&(count>=5)&(local_z>=self.change_z)&(coherence>=self.coherence)
                 &(support>=3)&(np.abs(d)>1.5*sigma)&(np.abs(d)<=self.max_point_share*absolute))
        # Limit uncorroborated outliers. This can also attenuate genuine isolated events.
        robust_delta=np.clip(d,-3*sigma,3*sigma)
        updated=self._estimate+self.alpha*robust_delta
        updated=np.where(changed,z,updated)
        updated=np.where(common,updated,z);updated[~valid]=np.nan
        squared=.5*(z-self._raw_previous)**2
        observation=np.minimum(squared,4*self._variance)
        variance=(1-self.noise_rate)*self._variance+self.noise_rate*observation
        learn=common&~changed
        self._variance=np.where(learn,np.maximum(variance,self.floor_variance),self._variance)
        self._variance[valid&~common]=self.initial_variance
        self._estimate=updated.astype(np.float32);self._raw_previous=z.copy()
        self._changes=changed
        self.previous=ts;self._frames+=1;self.last_change_fraction=float(changed.mean())
        out=np.exp(-self._estimate).astype(np.float32);out[~valid]=np.nan
        return FilterResult(out,self._frames,ts-self._start,reset_reason)

    def diagnostics(self):
        """Owned residual-scale/change maps; neither is calibrated confidence."""
        if self._variance is None:return None
        return dict(temporal_logK_scale=np.sqrt(self._variance).copy(),
                    supported_change_mask=self._changes.copy())
