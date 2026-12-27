import numpy as np
import pytest
from lsci_realtime import LatestFrameSlot
from lsci_realtime.runner import RealtimeRunner


def test_stale_input_and_late_output_are_counted_and_reset_preview():
    t=[0.];clock=lambda:t[0]
    slot=LatestFrameSlot(clock=clock)
    class Processor:
        def __init__(self):self.reasons=[];self.duration=.01
        def process(self,raw,ts,frame_id,*,reset_preview_reason=''):
            self.reasons.append(reset_preview_reason);t[0]+=self.duration;return frame_id
    p=Processor();runner=RealtimeRunner(p,slot,clock=clock);raw=np.ones((4,4),'u2')
    slot.publish(raw,0.,0);t[0]=.05
    a=runner.process_latest();assert not a.displayable and a.result is None and not p.reasons
    slot.publish(raw,.04,1);p.duration=.05
    b=runner.process_latest();assert not b.displayable and b.result==1
    slot.publish(raw,.08,2);p.duration=.01
    c=runner.process_latest();assert c.displayable
    assert p.reasons==['stale_input','previous_deadline_miss']
    assert runner.statistics()==dict(processed=2,delivered=1,late_outputs=1,stale_inputs=1,overwritten_inputs=0)
    assert runner.process_latest() is None


def test_deadline_configuration_rejects_nonfinite_budget():
    for fps in [0,-1,float('nan'),float('inf')]:
        with pytest.raises(ValueError):RealtimeRunner(None,LatestFrameSlot(),fps=fps)
