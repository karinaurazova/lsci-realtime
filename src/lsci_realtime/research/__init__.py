"""Opt-in ROI experiments; independent of the default streaming pipeline.

Coordinate compensation does not correct exposure blur or motion-induced
speckle decorrelation. Detector scores are not physiological confidence.
"""
from .memory import FractionalMemory
from .detector import LocalDetector, SharedGateMemory
from .tracking import HybridTracker, VesselTracker, sample_k

__all__ = ['FractionalMemory', 'LocalDetector', 'SharedGateMemory',
           'HybridTracker', 'VesselTracker', 'sample_k']
