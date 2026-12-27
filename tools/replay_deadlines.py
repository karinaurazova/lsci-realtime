"""Paced file-source test of the host-receipt deadline policy; not a camera test."""
import argparse
import json
from pathlib import Path
from threading import Thread,Event
from time import perf_counter,sleep

import cv2
import numpy as np
import tifffile
from lsci_realtime import Config,Pipeline,LatestFrameSlot,RealtimeRunner


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tiff',type=Path,required=True)
    p.add_argument('--frames',type=int,default=300)
    p.add_argument('--start',type=int,default=3600)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(2)
    with tifffile.TiffFile(a.tiff) as f:
        if a.frames<1 or a.start<0 or a.start+a.frames>len(f.pages):raise ValueError('Invalid frame range')
        shape=tuple(f.pages[a.start].shape)
    engine=Pipeline(shape,Config());slot=LatestFrameSlot();runner=RealtimeRunner(engine,slot)
    done=Event();ready=Event();start=Event();errors=[];origin=[None];deliveries=[]
    def produce():
        try:
            with tifffile.TiffFile(a.tiff) as f:
                # Resolve TIFF metadata/random access before starting paced arrivals.
                first=f.pages[a.start].asarray();ready.set();start.wait()
                for i in range(a.frames):
                    sleep(max(0.,origin[0]+i/25-perf_counter()))
                    raw=first if i==0 else f.pages[a.start+i].asarray()
                    slot.publish(raw,i/25,i)
        except Exception as e:errors.append(str(e))
        finally:ready.set();done.set()
    worker=Thread(target=produce);worker.start()
    ready.wait();origin[0]=perf_counter();start.set()
    while not done.is_set() or slot.depth:
        result=runner.process_latest()
        if result is None:sleep(.0005)
        else:deliveries.append(result)
    worker.join();engine.close()
    if errors:raise RuntimeError(errors[0])
    accepted=[d.host_age_ms for d in deliveries if d.displayable]
    report=dict(**runner.statistics(),source_frames=a.frames,target_fps=25,
                host_receipt_budget_ms=40,displayable_P99_host_age_ms=float(np.percentile(accepted,99)) if accepted else None,
                displayable_max_host_age_ms=float(max(accepted)) if accepted else None,
                all_displayable_within_host_budget=all(x<=40 for x in accepted),
                scheduled_source='Paced TIFF file reader; host receipt is before owned-frame copy',
                source_startup_metadata_lookup_excluded=True,
                scope='Ages are ready-to-display, not actual screen presentation; excludes camera SDK/exposure. Rejected frames are explicitly counted.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
