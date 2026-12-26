"""Offline paired evaluation helpers; no acquisition or private data imports."""
import numpy as np
from .detector import LocalDetector, SharedGateMemory


def gates(data, threshold):
    detector = LocalDetector(threshold=threshold)
    items = [detector.push(data['groups'][i], ts, data['reasons'][i],
                           data['allow_fast'][i])
             for i, ts in enumerate(data['times'])]
    if not items:
        raise ValueError('At least one sample required.')
    return {key: np.asarray([item[key] for item in items]) for key in items[0]}


def filtered(data, gate, order, tau):
    op = SharedGateMemory(order=order, tau=tau)
    return np.asarray([op.push(data['K'][i], ts,
                               {key: value[i] for key, value in gate.items()},
                               data['reasons'][i])
                       for i, ts in enumerate(data['times'])])


def zero_gate(data):
    return dict(mix=np.zeros_like(data['K']),
                reanchor=np.zeros_like(data['K'], dtype=bool))


def variance(output, burn=100):
    """Mean per-path sample log-variance, conditional on finite outputs."""
    values = np.asarray(output, dtype=float)
    log = np.full_like(values, np.nan)
    np.log(values, out=log, where=np.isfinite(values) & (values > 0))
    return float(np.nanvar(log[burn:], axis=0, ddof=1).mean())


def ema_scan(data, gate, taus, burn=100):
    """Vectorized actual backward-Euler EMA, including gaps and lost tracks.

    This is an offline calibrator. Candidate taus share the same gate; no
    event amplitudes are used for tuning. Independent validation is required.
    """
    taus = np.asarray(taus, dtype=float)
    if taus.ndim != 1 or not len(taus) or not np.isfinite(taus).all() or (taus <= 0).any():
        raise ValueError('Positive finite candidate time scales required.')
    times = np.asarray(data['times'], dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('Strictly increasing finite timestamps required.')
    values = np.asarray(data['K'], dtype=float)
    if values.ndim != 2 or len(times) != len(values) or len(times) <= burn + 1:
        raise ValueError('Enough time x patch samples required after burn-in.')
    x = np.full_like(values, np.nan)
    np.log(values, out=x, where=np.isfinite(values) & (values > 0))
    state = None
    output = []
    for i, ts in enumerate(times):
        reset = bool(data['reasons'][i]) or (i > 0 and ts - times[i-1] > .06)
        if state is None or reset:
            state = np.broadcast_to(x[i, :, None], (x.shape[1], len(taus))).copy()
        else:
            good = np.isfinite(state) & np.isfinite(x[i, :, None])
            dt = ts - times[i-1]
            slow = state + dt / (taus + dt) * (x[i, :, None] - state)
            value = slow + gate['mix'][i, :, None] * (x[i, :, None] - slow)
            state = np.where(good, value, x[i, :, None])
        if i >= burn:
            output.append(state.copy())
    return np.nanvar(np.asarray(output), axis=0, ddof=1).mean(axis=0)


def match_ema(data, gate, target_variance):
    if not np.isfinite(target_variance) or target_variance <= 0:
        raise ValueError('Positive finite target variance required.')
    taus = np.geomspace(.001, 2., 64)
    for _ in range(5):
        values = ema_scan(data, gate, taus)
        best = int(np.argmin(np.abs(np.log(values / target_variance))))
        result = float(taus[best]), float(values[best] / target_variance)
        taus = np.geomspace(taus[max(0, best-1)], taus[min(len(taus)-1, best+1)], 12)
    return result
