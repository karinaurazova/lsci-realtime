"""Per-stage compute tails on chronological local TIFF frames; no RAW export."""
import argparse
import csv
import gc
import json
import multiprocessing as mp
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import tifffile
import lsci_realtime.pipeline as module
from lsci_realtime import Config, Pipeline


def compete(stop):
    value=0
    while not stop.is_set():
        for i in range(20000):value=(value+i)%9973


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tiff',type=Path,required=True)
    p.add_argument('--start',type=int,default=3600)
    p.add_argument('--frames',type=int,default=600)
    p.add_argument('--warmup',type=int,default=40)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--backend',choices=['spawn','pooled'])
    p.add_argument('--preview',default='as3')
    p.add_argument('--load-workers',type=int,choices=[0,2],default=0)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2);meters={};gc_start=0.
    def measured(name,fn):
        def call(*args,**kwargs):
            t=perf_counter();r=fn(*args,**kwargs)
            meters[name]=meters.get(name,0.)+1000*(perf_counter()-t)
            return r
        return call
    def collect(phase,info):
        nonlocal gc_start
        if phase=='start':gc_start=perf_counter()
        else:meters['gc_ms']=meters.get('gc_ms',0.)+1000*(perf_counter()-gc_start)
    gc.callbacks.append(collect)
    stop=mp.Event();competitors=[mp.Process(target=compete,args=(stop,),daemon=True) for _ in range(a.load_workers)]
    for process in competitors:process.start()
    with tifffile.TiffFile(a.tiff) as f:
        if a.start<0 or a.start+a.frames+a.warmup>len(f.pages):raise ValueError('Invalid frame range')
        kwargs=dict(threads=a.threads,preview=a.preview)
        if a.backend:kwargs['native_backend']=a.backend
        engine=Pipeline(tuple(f.pages[a.start].shape),Config(**kwargs))
        actual_backend=getattr(engine.spatial,'backend','spawn')
        engine.spatial=measured('native_and_copy_ms',engine.spatial)
        engine.filter.push=measured('temporal_ms',engine.filter.push)
        for attr,name in [('resize','thumbnail_ms'),('GaussianBlur','thumbnail_blur_ms'),('phaseCorrelate','motion_ms')]:
            setattr(cv2,attr,measured(name,getattr(cv2,attr)))
        module.flow_index=measured('indices_ms',module.flow_index)
        module.rainbow=measured('colour_ms',module.rainbow)
        rows=[]
        for i in range(a.warmup+a.frames):
            meters.clear();t0=perf_counter();raw=f.pages[a.start+i].asarray();t1=perf_counter()
            result=engine.process(raw,i/25,i);t2=perf_counter()
            if i>=a.warmup:
                rows.append(dict(frame=i-a.warmup,read_ms=1000*(t1-t0),compute_ms=1000*(t2-t1),
                                 read_to_rgb_ms=1000*(t2-t0),**meters))
                if len(rows)%200==0:print('profile frames',len(rows),flush=True)
    stop.set()
    for process in competitors:process.join(timeout=3)
    gc.callbacks.remove(collect)
    columns=['frame','read_ms','compute_ms','read_to_rgb_ms','native_and_copy_ms','thumbnail_ms','thumbnail_blur_ms',
             'motion_ms','temporal_ms','indices_ms','colour_ms','gc_ms']
    with (a.output/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');w.writeheader();w.writerows(rows)
    values=np.array([r['compute_ms'] for r in rows])
    summary=dict(frames=a.frames,warmup=a.warmup,threads=a.threads,backend=actual_backend,preview=a.preview,
                 platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
                 competing_CPU_workers=a.load_workers,
                 input_shape=list(raw.shape),output_shape=list(result.k_current.shape),GC_enabled=gc.isenabled(),
                 P50_ms=float(np.percentile(values,50)),P95_ms=float(np.percentile(values,95)),
                 P99_ms=float(np.percentile(values,99)),max_ms=float(values.max()),over40=int((values>40).sum()),
                 stage_P99_ms={k:float(np.percentile([r.get(k,0.) for r in rows],99)) for k in columns[4:]},
                 slowest=sorted(rows,key=lambda r:r['compute_ms'],reverse=True)[:5],
                 scope='Chronological historical native TIFF; includes stage wrappers; excludes camera/GUI/input-slot copy')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='slowest'},indent=2),flush=True)


if __name__=='__main__':main()
