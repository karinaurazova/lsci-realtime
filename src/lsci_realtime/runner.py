"""Explicit host-age deadlines; misses are counted, never advertised as fixes."""
from dataclasses import dataclass
from time import perf_counter
from math import isfinite

from .pipeline import Result


@dataclass(frozen=True)
class Delivery:
    result: Result | None
    frame_id: int
    compute_ms: float
    host_age_ms: float
    displayable: bool
    reason: str


class RealtimeRunner:
    """Consume the latest owned frame, reject stale input/output for display.

    Deadline starts at host receipt before the SDK-buffer copy. Exposure, SDK
    queues and GUI delay are outside this clock boundary. A late numerical
    result is retained in Delivery.result; displayable=False must be honoured
    by the GUI. A finite experiment is not a hard real-time guarantee.
    """
    def __init__(self,pipeline,slot,*,fps=25.,clock=perf_counter):
        if not isfinite(fps) or fps<=0:raise ValueError('fps must be finite and positive')
        self.pipeline=pipeline;self.slot=slot;self.budget_ms=1000/fps;self.clock=clock
        self.stale_inputs=0;self.late_outputs=0;self.processed=0;self.delivered=0
        self._reset=''

    def process_latest(self):
        packet=self.slot.take()
        if packet is None:return None
        start=self.clock()
        if packet.host_received_at is None or not isfinite(packet.host_received_at) or not isfinite(start):
            raise ValueError('Host receipt clock is required; camera timestamp is not a substitute.')
        waiting=1000*(start-packet.host_received_at)
        if waiting<0:raise ValueError('Host clocks must use the same monotonic timebase')
        if waiting>self.budget_ms:
            self.stale_inputs+=1;self._reset='stale_input'
            return Delivery(None,packet.frame_id,0.,waiting,False,'stale_input')
        result=self.pipeline.process(packet.raw,packet.timestamp,packet.frame_id,reset_preview_reason=self._reset)
        end=self.clock()
        if not isfinite(end) or end<start:raise ValueError('Host clock must be finite and monotonic')
        compute=1000*(end-start);age=1000*(end-packet.host_received_at)
        self.processed+=1
        late=age>self.budget_ms
        if late:self.late_outputs+=1
        else:self.delivered+=1
        self._reset='previous_deadline_miss' if late else ''
        return Delivery(result,packet.frame_id,compute,age,not late,'late_output' if late else '')

    def statistics(self):
        return dict(processed=self.processed,delivered=self.delivered,late_outputs=self.late_outputs,
                    stale_inputs=self.stale_inputs,overwritten_inputs=self.slot.overwritten)
