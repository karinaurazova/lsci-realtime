"""Controlled K-domain tests and descriptive replay; no RAW or full-video export."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from lsci_realtime import CausalMedian3
from lsci_realtime.experimental import ChangeAwareEMA


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)


def controlled(out):
    rows=[];traces=[]
    base=np.full((32,32),.07,np.float32);base[8:11,4:28]=.04
    roi=np.s_[16:24,12:20]
    for noise in [.03,.08]:
        for seed in range(8):
            rng=np.random.default_rng(seed+20261221)
            filters={'as3':CausalMedian3(),'adaptive':ChangeAwareEMA()}
            signals={key:[] for key in ['truth','instant','as3','adaptive']};errors={key:[] for key in ['instant','as3','adaptive']}
            outlier={key:0. for key in errors}
            for i in range(220):
                truth=base.copy()
                if i==80 or 100<=i<120:truth[roi]*=.8
                if i==150:truth[roi]*=.97
                if i>=160:truth[roi]*=1+.12*np.sin(2*np.pi*2*(i-160)/25)
                k=(truth*np.exp(rng.normal(0,noise,base.shape))).astype(np.float32)
                if i==140:k[20,5]*=.3
                maps={'instant':k,**{name:op.push(k,i/25).k for name,op in filters.items()}}
                signals['truth'].append(float(truth[roi].mean()))
                for name,a in maps.items():
                    signals[name].append(float(a[roi].mean()))
                    if 60<=i<80:errors[name].append(float(np.mean((a-truth)**2)))
                    if i==140:outlier[name]=float(abs(a[20,5]-base[20,5])/(.7*base[20,5]))
            for name in errors:
                signal=np.array(signals[name]);baseline=float(np.mean(signal[60:80]))
                strong=(baseline-signal[80])/(.2*.07)
                weak=(baseline-signal[150])/(.03*.07)
                crossings=np.where(signal[100:112]<baseline-.1*.07)[0]
                t=np.arange(165,220)/25
                design=np.stack([np.ones_like(t),np.sin(2*np.pi*2*t),np.cos(2*np.pi*2*t)],axis=1)
                coefficients=np.linalg.lstsq(design,signal[165:220],rcond=None)[0]
                amplitude=float(np.hypot(*coefficients[1:]))/(.12*.07)
                rows.append(dict(noise_log_sigma=noise,seed=seed,method=name,
                                 stable_RMSE=float(np.sqrt(np.mean(errors[name]))),
                                 strong_one_frame_gain=float(strong),weak_one_frame_gain=float(weak),
                                 sustained_step_delay_ms=float(crossings[0]*40) if len(crossings) else 480.,
                                 isolated_outlier_retained_fraction=outlier[name],sine2Hz_amplitude_retained=amplitude))
                if seed==0 and noise==.03:
                    for i,value in enumerate(signal):traces.append(dict(frame=i,time_s=i/25,method=name,K=value,truth=signals['truth'][i]))
    write(out/'controlled_trials.csv',rows);write(out/'controlled_trace.csv',traces)
    summary=[]
    for noise in [.03,.08]:
        for method in ['instant','as3','adaptive']:
            selected=[r for r in rows if r['method']==method and r['noise_log_sigma']==noise]
            summary.append({**dict(noise_log_sigma=noise,method=method),**{
                key:float(np.median([r[key] for r in selected])) for key in selected[0] if key not in ['noise_log_sigma','seed','method']}})
    write(out/'controlled_summary.csv',summary)
    print('Controlled K-domain results:',json.dumps(summary,indent=2),flush=True)


def real_replay(bank,qc,out):
    import h5py
    import pandas as pd
    coords={'123545':[(390,250,10),(300,230,10),(350,465,7),(350,265,14),(175,300,14),(355,390,14)],
            '123952':[(238,280,10),(180,325,7),(265,355,7),(170,205,14),(150,260,14),(345,300,14)]}
    yy,xx=np.ogrid[:512,:512];rows=[];resets=[]
    for rec in ['123545','123952','130642']:
        q=pd.read_csv(qc/rec/'tables/FRAME_QC_AND_MAP_METRICS.csv')
        masks=[(xx-x)**2+(yy-y)**2<=r*r for x,y,r in coords.get(rec,[])]
        filters={'as3':CausalMedian3(),'adaptive':ChangeAwareEMA()};series={name:[] for name in ['instant','as3','adaptive']}
        reset_count=0;last=None;change=[]
        with h5py.File(bank/f'{rec}_ESTIMATORS512.h5') as f:
            for i in range(len(f['STD7'])):
                k=f['STD7'][i];ts=float(q.time.iloc[i]);intensity=float(q.median_intensity.iloc[i]);reasons=[]
                if q.motion_step_fullres_px.iloc[i]>4:reasons.append('motion_proxy')
                if last and abs(intensity/last-1)>.05:reasons.append('brightness_proxy')
                last=intensity;reset_count+=bool(reasons)
                maps={'instant':k,**{name:op.push(k,ts,';'.join(reasons)).k for name,op in filters.items()}}
                change.append(filters['adaptive'].last_change_fraction)
                for name,a in maps.items():series[name].append([float(np.nanmean(a[m])) for m in masks])
        if masks:
            for name,values in series.items():
                a=np.array(values);cv=np.std(a,axis=0)/np.mean(a,axis=0)
                contrasts=[np.median((a[:,j+3]-a[:,j])/(a[:,j+3]+1e-8)) for j in range(3)]
                rows.append(dict(recording=rec,method=name,median_ROI_CV=float(np.median(cv)),median_pair_contrast=float(np.median(contrasts)),
                                 mean_K=float(np.mean(a)),frames=len(a),scope='Fixed ROI candidates; no independent physiological ground truth'))
        resets.append(dict(recording=rec,frames=len(q),reset_frames=reset_count,
                           mean_adaptive_change_fraction=float(np.mean(change))))
    write(out/'real_summary.csv',rows);write(out/'replay_resets.csv',resets)
    print('Real cached-map replay complete; descriptive ROI summaries saved.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bank',type=Path)
    p.add_argument('--qc',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    controlled(a.output)
    if a.bank and a.qc:real_replay(a.bank,a.qc,a.output)


if __name__=='__main__':main()
