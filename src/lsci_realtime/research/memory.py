"""Experimental ROI filter: nonuniform L1 Caputo relaxation in log-K.

D_C^a y = (x-y)/tau^a, x=log(K). A moving lower terminal bounds stored
history. This is a short-memory approximation, not an exact full-history
fractional derivative and not a physical blood-flow model.
"""
from collections import deque
from math import gamma

import numpy as np


class FractionalMemory:
    def __init__(self, order=.5, tau=.08, memory_s=1., fps=25.):
        if not (0 < order <= 1 and tau > 0 and memory_s > 0 and fps > 0):
            raise ValueError('Positive finite settings and order in (0,1] required.')
        if not np.isfinite([order, tau, memory_s, fps]).all():
            raise ValueError('Settings must be finite.')
        self.order, self.tau, self.memory_s = order, tau, memory_s
        self.dt = 1/fps
        self.previous = None
        self.shape = None
        self.times = deque()
        self.states = deque()

    def push_log(self, x, timestamp, reset_reason=''):
        x = np.asarray(x, dtype=np.float64)
        ts = float(timestamp)
        if not np.isfinite(ts) or (self.previous is not None and ts <= self.previous):
            raise ValueError('Strictly increasing finite timestamps required.')
        if x.ndim != 1 or (self.shape is not None and x.shape != self.shape):
            raise ValueError('One vector of fixed ROI count required.')
        self.shape = x.shape
        gap = self.previous is not None and ts-self.previous > 1.5*self.dt
        if gap or reset_reason:
            self.times.clear(); self.states.clear()
        # Keep at least the last state as a boundary value. No future samples.
        while len(self.times) > 1 and ts-self.times[0] > self.memory_s+1e-12:
            self.times.popleft(); self.states.popleft()
        y = x.copy()
        if self.states:
            h = ts-self.times[-1]
            if self.order == 1:
                previous = self.states[-1]
                common = np.isfinite(x) & np.isfinite(previous)
                gain = h/(self.tau+h)
                y[common] = (1-gain)*previous[common]+gain*x[common]
            else:
                hist = np.stack(self.states)
                # Restart each ROI after its own missing value; no old-value fill.
                bad = np.where(~np.isfinite(hist), np.arange(len(hist))[:, None], -1)
                starts = bad.max(axis=0)+1
                for start in np.unique(starts):
                    cols = (starts == start) & np.isfinite(x)
                    if start == len(hist) or not cols.any():
                        continue
                    t = np.r_[np.asarray(self.times)[start:], ts]
                    a = ((ts-t[:-1])**(1-self.order)-(ts-t[1:])**(1-self.order))
                    a /= np.diff(t)*gamma(2-self.order)
                    # Convex form of the L1 recurrence avoids subtractive updates.
                    weights = np.r_[a[0], np.diff(a)]
                    lam = self.tau**(-self.order)
                    y[cols] = (lam*x[cols]+weights @ hist[start:, cols])/(lam+a[-1])
        y[~np.isfinite(x)] = np.nan
        self.previous = ts
        self.times.append(ts); self.states.append(y.copy())
        return y

    def push(self, k, timestamp, reset_reason=''):
        k = np.asarray(k, dtype=np.float64)
        valid = np.isfinite(k) & (k > 0)
        x = np.full_like(k, np.nan)
        np.log(k, out=x, where=valid)
        return np.exp(self.push_log(x, timestamp, reset_reason))


class MultiEMA:
    """Simple nonfractional multiscale control; fixed, untuned time constants."""
    def __init__(self, taus=(.02, .08, .32), fps=25.):
        self.taus = np.asarray(taus)[:, None]
        self.dt = 1/fps
        self.previous = None
        self.state = None

    def push(self, k, timestamp, reset_reason=''):
        k = np.asarray(k, dtype=np.float64)
        z = np.full_like(k, np.nan)
        np.log(k, out=z, where=np.isfinite(k) & (k > 0))
        if (self.state is None or reset_reason or timestamp-self.previous > 1.5*self.dt):
            self.state = np.broadcast_to(z, (len(self.taus), len(z))).copy()
        else:
            h = timestamp-self.previous
            gain = h/(self.taus+h)
            good = np.isfinite(self.state) & np.isfinite(z)[None, :]
            self.state = np.where(good, self.state+gain*(z-self.state), z)
        self.previous = timestamp
        return np.exp(self.state.mean(axis=0))


def matched_ema_tau(order=.5, tau=.08, memory_s=1., dt=.04):
    """Match stationary iid log-noise gain; no real-video tuning.

    Once the memory window is full, the truncated recurrence is LTI on a
    uniform grid. Calculate its unit impulse response and match sum(h**2)
    to the analytic first-order EMA variance gain beta/(2-beta).
    """
    if not np.isfinite([order,tau,memory_s,dt]).all() or not (0<order<=1 and tau>0 and memory_s>=dt>0):
        raise ValueError('Finite settings, order in (0,1] and memory >= dt > 0 required.')
    if order==1:
        beta=dt/(tau+dt)
        return tau,beta/(2-beta),1.
    ages = np.arange(round(memory_s/dt)+1)*dt
    t = np.r_[-ages[::-1], dt]
    t = t[t >= dt-memory_s-1e-10]
    a = ((dt-t[:-1])**(1-order)-(dt-t[1:])**(1-order))
    a /= np.diff(t)*gamma(2-order)
    lam = tau**(-order)
    c = np.r_[a[0], np.diff(a)]/(lam+a[-1])
    b = lam/(lam+a[-1])
    hist = np.zeros(len(c)); impulse=[]
    for i in range(10000):
        v = float(c @ hist)+(b if i == 0 else 0.)
        impulse.append(v); hist[:-1] = hist[1:]; hist[-1] = v
    variance_gain = float(np.sum(np.square(impulse)))
    beta = 2*variance_gain/(1+variance_gain)
    return dt*(1/beta-1), variance_gain, float(np.sum(impulse))
