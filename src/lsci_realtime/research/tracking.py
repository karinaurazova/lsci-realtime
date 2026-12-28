"""Causal local anatomical template tracking; never warp RAW before K."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class TrackResult:
    centers: np.ndarray
    valid: np.ndarray
    ncc: np.ndarray
    ambiguity_gap: np.ndarray
    backward_error: np.ndarray
    reacquired: np.ndarray
    global_step: np.ndarray
    phase_response: float
    model_only: np.ndarray | None = None
    global_matrix: np.ndarray | None = None


def anatomy(raw,mode='lowpass'):
    a=np.asarray(raw,dtype=np.float32)
    if a.ndim!=2 or not np.isfinite(a).all():raise ValueError('Finite 2D intensity image required.')
    smooth=cv2.GaussianBlur(a,(0,0),1.5)
    if mode=='lowpass':return smooth
    if mode=='relative_bandpass':
        background=cv2.GaussianBlur(a,(0,0),6.)
        return (smooth-background)/np.maximum(background,1.)
    raise ValueError('Unknown anatomical representation.')


def _match(image,template,prediction,search):
    radius=template.shape[0]//2;half=radius+search
    if not np.isfinite(prediction).all():return None
    x,y=np.rint(prediction).astype(int)
    x0=max(0,x-half);y0=max(0,y-half);x1=min(image.shape[1],x+half+1);y1=min(image.shape[0],y+half+1)
    crop=image[y0:y1,x0:x1]
    if crop.shape[0]<template.shape[0] or crop.shape[1]<template.shape[1]:return None
    score=cv2.matchTemplate(crop,template,cv2.TM_CCOEFF_NORMED)
    _,best,_,loc=cv2.minMaxLoc(score);bx,by=loc
    dx=dy=0.
    if 0<bx<score.shape[1]-1:
        z=score[by,bx-1:bx+2];den=float(z[0]-2*z[1]+z[2])
        if den<0:dx=float(np.clip(.5*(z[0]-z[2])/den,-.75,.75))
    if 0<by<score.shape[0]-1:
        z=score[by-1:by+2,bx];den=float(z[0]-2*z[1]+z[2])
        if den<0:dy=float(np.clip(.5*(z[0]-z[2])/den,-.75,.75))
    other=score.copy();other[max(0,by-2):by+3,max(0,bx-2):bx+3]=-1
    gap=float(best-np.max(other))
    center=np.array([x0+radius+bx+dx,y0+radius+by+dy])
    edge=((bx==0 and x0>0) or (bx==score.shape[1]-1 and x1<image.shape[1])
          or (by==0 and y0>0) or (by==score.shape[0]-1 and y1<image.shape[0]))
    return center,float(best),gap,edge


class VesselTracker:
    """Fixed reference templates avoid accumulating template-update drift.

    Tracks local translation of a vessel neighbourhood, not validated vessel
    identity. High NCC alone cannot distinguish tissue from a similar object.
    Failed tracks return NaN positions; old positions only seed reacquisition.
    """
    def __init__(self,centers,template_radius=20,search=8,min_ncc=.90,min_gap=.002,max_fb=.75,mode='lowpass'):
        self.reference_centers=np.array(centers,dtype=float,copy=True)
        if (self.reference_centers.ndim!=2 or self.reference_centers.shape[1]!=2
                or not len(self.reference_centers) or not np.isfinite(self.reference_centers).all()):
            raise ValueError('Expected nonempty finite P x xy centers.')
        if (not isinstance(template_radius,(int,np.integer)) or template_radius<1
                or not isinstance(search,(int,np.integer)) or search<3
                or not np.isfinite([min_ncc,min_gap,max_fb]).all()
                or not -1<=min_ncc<=1 or min_gap<0 or max_fb<0):
            raise ValueError('Invalid template, search or quality settings.')
        self.radius=template_radius;self.search=search;self.min_ncc=min_ncc;self.min_gap=min_gap;self.max_fb=max_fb
        self.mode=mode
        self.reference=None;self.previous=None;self.templates=None;self.positions=self.reference_centers.copy()
        self.was_valid=np.zeros(len(centers),bool);self.global_shift=np.zeros(2);self.hann=None

    def push(self,raw):
        image=anatomy(raw,self.mode);P=len(self.positions)
        if self.reference is None:
            r=self.radius;c=self.reference_centers
            if ((c[:,0]-r<0)|(c[:,1]-r<0)|(c[:,0]+r>=image.shape[1])|(c[:,1]+r>=image.shape[0])).any():
                raise ValueError('Reference templates must fit inside the intensity image.')
            self.reference=image.copy();self.previous=image.copy()
            self.hann=cv2.createHanningWindow((image.shape[1],image.shape[0]),cv2.CV_32F)
            self.templates=[];valid=[]
            for center in self.reference_centers:
                t=cv2.getRectSubPix(image,(2*self.radius+1,2*self.radius+1),tuple(center.astype(float)))
                self.templates.append(t)
                valid.append(np.std(t)>max(.005*abs(float(t.mean())),1e-5))
            self.was_valid=np.array(valid)
            centers=np.where(self.was_valid[:,None],self.positions,np.nan)
            return TrackResult(centers,self.was_valid.copy(),np.ones(P),np.ones(P),np.zeros(P),np.zeros(P,bool),np.zeros(2),1.)
        if image.shape!=self.reference.shape:raise ValueError('Image shape cannot change.')
        previous=(self.previous-self.previous.mean())/(self.previous.std()+1e-6)
        current=(image-image.mean())/(image.std()+1e-6)
        step,response=cv2.phaseCorrelate(previous.copy(),current.copy(),self.hann)
        step=np.asarray(step)
        if not np.isfinite(step).all() or response<.5 or np.linalg.norm(step)>8:step=np.zeros(2)
        self.global_shift+=step
        centers=np.full((P,2),np.nan);valid=np.zeros(P,bool)
        ncc=np.full(P,np.nan);gap=np.full(P,np.nan);fb=np.full(P,np.nan);reacquired=np.zeros(P,bool)
        for j,t in enumerate(self.templates):
            prediction=self.positions[j]+step if self.was_valid[j] else self.reference_centers[j]+self.global_shift
            search=self.search if self.was_valid[j] else 16
            found=_match(image,t,prediction,search)
            if found is None:continue
            center,ncc[j],gap[j],edge=found
            candidate=cv2.getRectSubPix(image,t.shape[::-1],tuple(center.astype(float)))
            back=_match(self.reference,candidate,self.reference_centers[j],3)
            if back is not None:fb[j]=np.linalg.norm(back[0]-self.reference_centers[j])
            valid[j]=(not edge and ncc[j]>=self.min_ncc and gap[j]>=self.min_gap
                      and np.isfinite(fb[j]) and fb[j]<=self.max_fb)
            if valid[j]:
                centers[j]=center;self.positions[j]=center
                reacquired[j]=not self.was_valid[j]
        self.was_valid=valid.copy();self.previous=image.copy()
        return TrackResult(centers,valid,ncc,gap,fb,reacquired,step,float(response))


class HybridTracker:
    """Strict local tracks plus explicitly flagged rigid-model transport.

    Model-only positions are not independently validated local vessel tracks.
    The reference mask uses the anatomical neighbourhoods of the initial ROIs.
    """
    def __init__(self,centers,global_resolution=256,global_iterations=40):
        if (not isinstance(global_resolution,(int,np.integer)) or global_resolution<32
                or not isinstance(global_iterations,(int,np.integer)) or global_iterations<1):
            raise ValueError('Positive integer iteration count and resolution >=32 required.')
        self.centers=np.array(centers,float,copy=True);self.local=VesselTracker(centers)
        self.reference=None;self.matrix=np.eye(2,3,dtype=np.float32)
        self.previous_valid=np.zeros(len(centers),bool)
        self.global_resolution=global_resolution;self.global_iterations=global_iterations

    def push(self,raw):
        local=self.local.push(raw);image=anatomy(raw)
        scale=min(1.,self.global_resolution/max(image.shape))
        small=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        small=(small-small.mean())/(small.std()+1e-6)
        if self.reference is None:
            self.reference=small.copy();mask=np.zeros(small.shape,'u1')
            for center in self.centers:
                cv2.circle(mask,tuple(np.rint(center*scale).astype(int)),max(12,round(38*scale)),1,-1)
            self.mask=mask;self.previous_valid=local.valid.copy()
            local.model_only=np.zeros(len(self.centers),bool);local.global_matrix=np.eye(2,3,dtype=np.float32)
            return local
        criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,self.global_iterations,1e-4)
        global_ok=False;forward=np.eye(2,3,dtype=np.float32)
        try:
            cc,forward=cv2.findTransformECC(self.reference,small,self.matrix.copy(),cv2.MOTION_EUCLIDEAN,criteria,self.mask,5)
            bc,back=cv2.findTransformECC(small,self.reference,cv2.invertAffineTransform(forward),cv2.MOTION_EUCLIDEAN,criteria,self.mask,5)
            small_centers=self.centers*scale+(scale-1)/2
            projected=small_centers@forward[:,:2].T+forward[:,2]
            returned=projected@back[:,:2].T+back[:,2]
            error=np.max(np.linalg.norm(returned-small_centers,axis=1))/scale
            rotation=abs(np.degrees(np.arctan2(forward[1,0],forward[0,0])))
            global_ok=bool(cc>=.90 and bc>=.90 and error<=.75 and rotation<=3.)
        except cv2.error:pass
        matrix=forward.copy();offset=np.full(2,(scale-1)/2)
        matrix[:,2]=(forward[:,:2]@offset+forward[:,2]-offset)/scale
        out=local.centers.copy();valid=local.valid.copy();model_only=np.zeros(len(out),bool)
        if global_ok:
            self.matrix=forward.copy()
            predicted=self.centers@matrix[:,:2].T+matrix[:,2]
            for j in range(len(out)):
                if valid[j]:continue
                x,y=predicted[j];r=self.local.radius
                if x-r<0 or y-r<0 or x+r>=image.shape[1] or y+r>=image.shape[0]:continue
                candidate=cv2.getRectSubPix(image,(2*r+1,2*r+1),(float(x),float(y)))
                template=self.local.templates[j]
                a=candidate-candidate.mean();b=template-template.mean()
                ncc=float(np.sum(a*b)/(np.sqrt(np.sum(a*a)*np.sum(b*b))+1e-12))
                if ncc>=.90:
                    out[j]=predicted[j];valid[j]=True;model_only[j]=True
        reacquired=valid&~self.previous_valid;self.previous_valid=valid.copy()
        local.centers=out;local.valid=valid;local.model_only=model_only;local.reacquired=reacquired
        local.global_matrix=matrix if global_ok else np.eye(2,3,dtype=np.float32)
        return local


Y,X=np.mgrid[-8:9,-8:9]
R2=X*X+Y*Y
TARGET=R2<=9;SURROUND=(R2>=25)&(R2<=64)
SECTOR=np.clip(((np.arctan2(Y,X)+np.pi)/(2*np.pi)*3).astype(int),0,2)
OFFSETS=np.stack([X.ravel(),Y.ravel()],axis=-1)


def sample_k(k,centers,rotation=None):
    """Bilinear sampling of already formed K; require valid contributing pixels."""
    k=np.asarray(k,dtype=np.float32);centers=np.asarray(centers,dtype=float)
    offsets=OFFSETS if rotation is None else OFFSETS@np.asarray(rotation).T
    xy=centers[:,None,:]+offsets[None,:,:]
    ok=np.isfinite(xy).all(axis=2);xy=np.nan_to_num(xy,nan=-1000).astype(np.float32)
    finite=np.isfinite(k)&(k>0)
    numerator=cv2.remap(np.where(finite,k,0.),xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    weight=cv2.remap(finite.astype(np.float32),xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    values=np.full_like(numerator,np.nan)
    np.divide(numerator,weight,out=values,where=ok&(weight==1.))
    def mean(mask):
        a=values[:,mask.ravel()];good=np.isfinite(a)
        n=good.sum(axis=1);v=np.where(good,a,0.).sum(axis=1,dtype=np.float64)/np.maximum(n,1)
        return np.where(n>=.8*a.shape[1],v,np.nan)
    groups=np.stack([np.stack([mean(TARGET&(SECTOR==g)),mean(SURROUND&(SECTOR==g))],axis=1) for g in range(3)],axis=1)
    return dict(K=mean(TARGET),groups=groups,pixels=values[:,TARGET.ravel()],valid_fraction=np.isfinite(values[:,TARGET.ravel()]).mean(axis=1))
