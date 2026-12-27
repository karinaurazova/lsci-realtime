"""Opt-in K-coordinate tracking; synthetic execution example, not physiology.

For quantitative comparison, choose threshold/EMA tau on separate event-free
calibration data after tracking, then validate noise equality on new data.
The demonstration values below are illustrative and are NOT a matched pair.
"""
import cv2
import numpy as np
from lsci_realtime import Config, Pipeline
from lsci_realtime.research import HybridTracker, LocalDetector, SharedGateMemory, sample_k


def process_rois(frames, shape, centers, *, ema_tau_s, threshold=3., accept_model_only=False):
    """Yield owned ROI outputs for (RAW, timestamp, frame_id) tuples.

    Centers use the reduced K grid, in (x,y) order. The pipeline computes
    native K first; only the separate intensity tracking image is resized.
    Original QC warnings reset both memories. Numerical current K is retained
    with its warnings. Geometry acceptance is not physiological acceptance.
    """
    tracker=HybridTracker(centers)
    detector=LocalDetector(threshold=threshold)
    fractional=SharedGateMemory(order=.5,tau=.08)
    ema=SharedGateMemory(order=1.,tau=ema_tau_s)
    with Pipeline(shape,Config(fps=25,threads=2,preview='instant')) as pipeline:
        for raw,ts,frame_id in frames:
            result=pipeline.process(raw,timestamp=ts,frame_id=frame_id)
            k=result.k_current
            intensity=cv2.resize(raw.astype('f4'),k.shape[::-1],interpolation=cv2.INTER_AREA)
            track=tracker.push(intensity)
            geometry_valid=track.valid & (accept_model_only | ~track.model_only)
            points=np.where(geometry_valid[:,None],track.centers,np.nan)
            samples=sample_k(k,points,track.global_matrix[:,:2])
            reason=','.join(result.quality.flags)
            gate=detector.push(samples['groups'],ts,reason,geometry_valid)
            yield dict(timestamp=ts,geometry_valid=geometry_valid.copy(),
                       model_only=track.model_only.copy(),centers=points.copy(),
                       quality_flags=tuple(result.quality.flags),current_k=samples['K'],
                       fractional_k=fractional.push(samples['K'],ts,gate,reason),
                       ema_k=ema.push(samples['K'],ts,gate,reason),gate=gate)


def main():
    rng=np.random.default_rng(42);shape=(512,512);y,x=np.mgrid[:512,:512]
    low=cv2.GaussianBlur(rng.normal(0,200,shape).astype('f4'),(0,0),12.)
    reference=1200+100*np.sin(x/27)+100*np.cos(y/37)+8*low
    def frames():
        for i in range(32):
            raw=np.clip(reference+rng.normal(0,100,shape),1,4094).astype('u2')
            yield raw,i/25,i
    output=list(process_rois(frames(),shape,[[64,64]],ema_tau_s=.12))
    assert len(output)==32
    assert output[-1]['current_k'].shape==(1,)
    print('Synthetic ROI example completed: 32 frames; illustrative, unmatched memory settings.')


if __name__=='__main__':main()
