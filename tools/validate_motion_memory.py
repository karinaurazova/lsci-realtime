"""Known geometric motion, noise matching after tracking, weak-event tests.

Standalone procedural-anatomy validation. Analytical K at measured
coordinates plus interpolated sensor-lattice
noise. This is an image-coordinate model, not speckle/exposure physics.
"""
import json
import argparse
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from lsci_realtime.research.tracking import HybridTracker,TARGET,SURROUND,SECTOR,OFFSETS
from lsci_realtime.research.evaluation import gates,filtered,variance,match_ema

# This portable run uses procedural anatomy, not the private reference crop.
OUT=Path('outputs/motion-memory');CACHE=OUT/'cache'
N=500;CAL_N=400;VAL_N=500;EVENT_N=180
CAL_B=64;VAL_B=48;EVENT_B=24


def synthetic_reference():
    rng=np.random.default_rng(20261226)
    y,x=np.mgrid[:96,:96]
    texture=cv2.GaussianBlur(rng.normal(0,1,(96,96)).astype('f4'),(0,0),1.)
    vessel=np.exp(-(x-48-4*np.sin(y/12))**2/8.)
    return (500+90*texture-90*vessel+20*np.sin(y/9)+15*np.cos(x/11)).astype('f4')


def pose_paths(label,seeds):
    reference=synthetic_reference()
    estimated=[];actual=[];valid=[];rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);phase=rng.uniform(0,2*np.pi,2)
        tracker=HybridTracker([[48,48]]);e=[];truth=[];ok=[]
        for i in range(N):
            t=i/25
            delta=np.array([1.2*(np.sin(2*np.pi*.65*t+phase[0])-np.sin(phase[0])),
                            .8*(np.sin(2*np.pi*.43*t+phase[1])-np.sin(phase[1]))])
            image=cv2.warpAffine(reference,np.array([[1,0,delta[0]],[0,1,delta[1]]],'f4'),(96,96),borderMode=cv2.BORDER_REFLECT)
            image=image*(1+.08*np.sin(t*.8))+rng.normal(0,.01*np.median(reference),image.shape).astype('f4')
            if i==0:image=reference.copy()
            r=tracker.push(image);offset=r.centers[0]-48
            e.append(offset);truth.append(delta);ok.append(r.valid[0])
            rows.append(dict(split=label,seed=seed,frame=i,accepted=r.valid[0],model_only=r.model_only[0],
                             dx_true=delta[0],dy_true=delta[1],dx_est=offset[0],dy_est=offset[1],
                             error=np.linalg.norm(offset-delta) if r.valid[0] else np.nan))
        estimated.append(e);actual.append(truth);valid.append(ok)
        print('Known-motion tracker',label,seed,flush=True)
    np.savez_compressed(CACHE/f'POSE_{label}.npz',estimated=np.transpose(estimated,(1,0,2)),
                        actual=np.transpose(actual,(1,0,2)),valid=np.transpose(valid,(1,0)))
    pd.DataFrame(rows).to_csv(OUT/f'POSE_{label}.csv',index=False)


MASKS=[TARGET&(SECTOR==g) for g in range(3)]+[SURROUND&(SECTOR==g) for g in range(3)]
SAMPLE_W=np.stack([m.ravel()/m.sum() for m in MASKS],axis=-1)
_yy,_xx=np.mgrid[-16:17,-16:17]
_target=(_xx*_xx+_yy*_yy)<=9
_effective=gaussian_filter(_target.astype(float)/_target.sum(),.8,mode='constant',truncate=3.)
NOISE_GAIN=np.sqrt(np.sum(_effective**2))


def generate(label,seeds,rho,sigma,motion,n,event_duration=0,amplitude=.03):
    with np.load(CACHE/f'POSE_{label}.npz') as p:
        B=len(seeds);ix=np.arange(B)%p['estimated'].shape[1]
        truth=p['actual'][:n,ix].copy() if motion else np.zeros((n,B,2))
        estimate=p['estimated'][:n,ix].copy() if motion else np.zeros((n,B,2))
        accepted=p['valid'][:n,ix].copy() if motion else np.ones((n,B),bool)
    rngs=[np.random.default_rng(seed) for seed in seeds]
    noise=np.stack([rng.normal(size=(n,33,33)).astype('f4') for rng in rngs],axis=1)
    common=np.stack([rng.normal(size=n).astype('f4') for rng in rngs],axis=1)
    for i in range(1,n):
        noise[i]=rho*noise[i-1]+np.sqrt(1-rho*rho)*noise[i]
        common[i]=rho*common[i-1]+np.sqrt(1-rho*rho)*common[i]
    noise=gaussian_filter(noise,(0,0,.8,.8),mode='constant',truncate=3.)
    arms={arm:{key:[] for key in ['K','groups','event_oracle_input']} for arm in ['fixed','tracked','oracle']}
    for i in range(n):
        image=noise[i].reshape(B*33,33)
        for arm,offset in [('fixed',np.zeros((B,2))),('tracked',estimate[i]),('oracle',truth[i])]:
            coords=np.nan_to_num(offset[:,None,:]+OFFSETS[None,:,:],nan=0.)
            mapx=(coords[:,:,0]+16).astype('f4')
            mapy=(coords[:,:,1]+16+np.arange(B)[:,None]*33).astype('f4')
            sample=cv2.remap(image,mapx,mapy,cv2.INTER_LINEAR)
            world=coords-truth[i,:,None,:]
            field=.075-.025*np.exp(-(world[:,:,0]-.8)**2/(2*2.**2))
            perturb=(event_duration>0 and 100<=i<100+event_duration)
            if perturb:
                footprint=np.clip((3.5-np.linalg.norm(world,axis=-1))/.5,0.,1.)
                field*=1-amplitude*footprint
            lognoise=sigma*(np.sqrt(.3)*sample/NOISE_GAIN+np.sqrt(.7)*common[i,:,None])
            pixels=field*np.exp(lognoise)
            k=pixels[:,TARGET.ravel()].mean(axis=1)
            features=pixels@SAMPLE_W
            groups=np.stack([features[:,:3],features[:,3:]],axis=-1)
            k[~accepted[i]]=np.nan;groups[~accepted[i]]=np.nan
            arms[arm]['K'].append(k);arms[arm]['groups'].append(groups)
    for arm,a in arms.items():
        a.pop('event_oracle_input')
        a['K']=np.asarray(a['K']);a['groups']=np.asarray(a['groups'])
        a.update(times=np.arange(n)/25,reasons=np.array(['']*n),allow_fast=accepted.copy())
    return arms



CASES=[(False,0.,.01),(True,0.,.01),(True,.7,.01),(True,.7,.02)]


def calibrate():
    rows=[]
    for motion,rho,sigma in CASES:
        d=generate('calibration',range(2027010100,2027010100+CAL_B),rho,sigma,motion,CAL_N)['tracked']
        raw=gates(d,1e9);mask=raw['ready'][100:]&np.isfinite(d['K'][100:])
        threshold=max(1.,float(np.quantile(raw['score'][100:][mask],.99)))
        g=gates(d,threshold);f=filtered(d,g,.5,.08);tau,ratio=match_ema(d,g,variance(f))
        rows.append(dict(motion=motion,rho=rho,sigma=sigma,threshold=threshold,ema_tau_s=tau,
                         calibration_ratio=ratio,calibration_coverage=float(np.isfinite(d['K']).mean())))
        print('Post-tracking noise calibration',motion,rho,sigma,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'POST_TRACKING_CALIBRATION.csv',index=False)
    return pd.DataFrame(rows)


def validate(calibration,events_only=False):
    rows=[];gains=[];traces=[]
    for _,cfg in calibration.iterrows():
        if not events_only:
            data=generate('validation',range(2027010200,2027010200+VAL_B),cfg.rho,cfg.sigma,bool(cfg.motion),VAL_N)
            for arm,d in data.items():
                g=gates(d,cfg.threshold);f=filtered(d,g,.5,.08);e=filtered(d,g,1.,cfg.ema_tau_s)
                ready=g['ready'][100:]&np.isfinite(d['K'][100:])
                ratio=variance(e)/variance(f)
                rows.append(dict(motion=cfg.motion,rho=cfg.rho,sigma=cfg.sigma,arm=arm,coverage=float(np.isfinite(d['K']).mean()),
                                 ready_fraction=float(ready.mean()),null_candidate_fraction=float(g['detected'][100:][ready].mean()) if ready.any() else np.nan,
                                 output_variance_ratio=ratio,matched_within_5_percent=abs(ratio-1)<=.05,
                                 fractional_variance=variance(f),ema_variance=variance(e)))
        # Fixed parameters and new noise paths for paired weak events.
        baseline=generate('events',range(2027010300,2027010300+EVENT_B),cfg.rho,cfg.sigma,bool(cfg.motion),EVENT_N)
        base_outputs={}
        for arm,d in baseline.items():
            g=gates(d,cfg.threshold)
            base_outputs[arm]={'frac':filtered(d,g,.5,.08),'ema':filtered(d,g,1.,cfg.ema_tau_s)}
        for duration in [1,2,3]:
            changed=generate('events',range(2027010300,2027010300+EVENT_B),cfg.rho,cfg.sigma,bool(cfg.motion),EVENT_N,event_duration=duration)
            for arm,d in changed.items():
                g=gates(d,cfg.threshold)
                for method,order,tau in [('frac',.5,.08),('ema',1.,cfg.ema_tau_s)]:
                    y=filtered(d,g,order,tau);ref=base_outputs[arm][method]
                    for b in range(y.shape[1]):
                        denom=.03*baseline['oracle']['K'][100:100+duration,b]
                        response=(ref[100:100+duration,b]-y[100:100+duration,b])/denom
                        tail_response=(ref[100:120,b]-y[100:120,b])/(.03*baseline['oracle']['K'][100:120,b])
                        ideal=np.zeros(20);ideal[:duration]=1.
                        det=g['detected'][100:100+duration,b];first=np.flatnonzero(det)
                        gains.append(dict(motion=cfg.motion,rho=cfg.rho,sigma=cfg.sigma,arm=arm,method=method,seed=b,duration=duration,
                                          retained_first=float(response[0]),retained_peak=float(np.nanmax(response)),
                                          detected_during_event=bool(det.any()),delay_ms=float(first[0]*40) if len(first) else np.nan,
                                          response_NRMSE=float(np.sqrt(np.nanmean((tail_response-ideal)**2))),
                                          mean_event_gain_error=float(np.nanmean(np.abs(response-1))),
                                          overshoot=bool(np.nanmax(response)>1.1),
                                          valid_event_fraction=float(np.isfinite(response).mean())))
                    if cfg.motion and cfg.rho==0 and cfg.sigma==.01 and method=='frac' and duration==3:
                        for i in range(85,125):traces.append(dict(frame=i,arm=arm,K=y[i,0],baseline=ref[i,0],current=d['K'][i,0]))
        print('Independent motion/noise/event validation',cfg.motion,cfg.rho,cfg.sigma,flush=True)
    if not events_only:pd.DataFrame(rows).to_csv(OUT/'CONTROLLED_NULL.csv',index=False)
    pd.DataFrame(gains).to_csv(OUT/'CONTROLLED_WEAK_EVENTS.csv',index=False)
    pd.DataFrame(traces).to_csv(OUT/'CONTROLLED_TRACE.csv',index=False)


def main():
    global OUT,CACHE,N,CAL_N,VAL_N,EVENT_N,CAL_B,VAL_B,EVENT_B
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--quick',action='store_true',help='Small execution check; not the recorded validation')
    args=parser.parse_args()
    OUT=args.output;CACHE=OUT/'cache';OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    if args.quick:
        N=180;CAL_N=160;VAL_N=180;EVENT_N=160;CAL_B=VAL_B=EVENT_B=4
    cv2.setNumThreads(2)
    pose_counts=[2,2,2] if args.quick else [8,12,12]
    for (label,seed),count in zip([('calibration',2026123200),('validation',2026123300),('events',2026123400)],pose_counts):
        pose_paths(label,range(seed,seed+count))
    c=calibrate();validate(c)
    result=pd.read_csv(OUT/'CONTROLLED_NULL.csv');tracked=result[result.arm=='tracked']
    pose=pd.read_csv(OUT/'POSE_validation.csv')
    import platform
    summary=dict(reference='Procedural anatomy; no clinical pixels or private files',quick=args.quick,
                 scope='Image-coordinate model, not optical speckle or exposure physics',
                 calibration_K_paths=CAL_B,validation_K_paths=VAL_B,event_K_paths=EVENT_B,
                 anatomical_path_counts=pose_counts,anatomical_paths_repeated_across_K_paths=True,
                 post_tracking_variance_ratios=tracked.output_variance_ratio.tolist(),
                 all_tracked_noise_matches_within_5_percent=bool(tracked.matched_within_5_percent.all()),
                 controlled_tracking_coverage=float(pose.accepted.mean()),
                 controlled_tracking_P95_error=float(pose.error.quantile(.95)),
                 python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__)
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
