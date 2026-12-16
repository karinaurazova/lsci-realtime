"""Sketch of the SDK boundary, not a driver for a specific camera.

Run the producer from the camera callback and the consumer from one worker.
Configure the SDK to avoid stale queued frames. Real timestamps, exposure,
hardware IDs, drop counters and display timing must come from the SDK/system.
"""
from lsci_realtime import LatestFrameSlot, Pipeline


class CameraAdapter:
    def __init__(self, shape=(2048,2048)):
        self.pending=LatestFrameSlot()
        self.processor=Pipeline(shape)

    def on_frame(self, raw, hardware_timestamp_seconds, hardware_frame_id):
        # Copies the SDK buffer before the callback returns.
        self.pending.publish(raw,hardware_timestamp_seconds,hardware_frame_id)

    def process_latest(self):
        frame=self.pending.take()
        if frame is None:
            return None
        return self.processor.process(frame.raw,frame.timestamp,frame.frame_id)

# The acquisition worker, GUI, recorder and shutdown logic belong to the host
# application. Observe pending.overwritten and the SDK's independent drop count.
