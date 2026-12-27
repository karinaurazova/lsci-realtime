"""Sketch of the SDK boundary, not a driver for a specific camera.

Run the producer from the camera callback and the consumer from one worker.
Configure the SDK to avoid stale queued frames. Real timestamps, exposure,
hardware IDs, drop counters and display timing must come from the SDK/system.
"""
from lsci_realtime import LatestFrameSlot, Pipeline, RealtimeRunner


class CameraAdapter:
    def __init__(self, shape=(2048,2048)):
        self.pending=LatestFrameSlot()
        self.processor=Pipeline(shape)
        self.runner=RealtimeRunner(self.processor,self.pending)

    def on_frame(self, raw, hardware_timestamp_seconds, hardware_frame_id):
        # Copies the SDK buffer before the callback returns.
        self.pending.publish(raw,hardware_timestamp_seconds,hardware_frame_id)

    def process_latest(self):
        # A GUI must check delivery.displayable; a late result is still retained
        # for analysis. Statistics count all stale/late/overwritten frames.
        return self.runner.process_latest()

    def close(self):
        self.processor.close()

# The acquisition worker, GUI, recorder and shutdown logic belong to the host
# application. Observe pending.overwritten and the SDK's independent drop count.
