import numpy as np
import pytest
from math import gamma
from lsci_realtime.research.memory import FractionalMemory, matched_ema_tau


def test_nonuniform_recurrence_satisfies_full_history_l1_equation():
    t = np.array([0., .038, .080, .119, .161, .201])
    x = np.array([0., .1, -.2, .4, .3, -.1])
    op = FractionalMemory(order=.6, tau=.09, memory_s=10.)
    y = np.array([op.push_log(np.array([v]), ts)[0] for v, ts in zip(x, t)])
    for n in range(1, len(t)):
        derivative = 0.
        for j in range(n):
            derivative += (y[j+1]-y[j])/(t[j+1]-t[j])*((t[n]-t[j])**.4-(t[n]-t[j+1])**.4)/gamma(1.4)
        np.testing.assert_allclose(derivative, (x[n]-y[n])/.09**.6, atol=1e-12)


def test_integer_limit_matches_backward_euler_ema_and_constants():
    op = FractionalMemory(order=1, tau=.08)
    y = 0.
    for i in range(20):
        x = float(i >= 5)
        if i: y = 2*y/3+x/3
        np.testing.assert_allclose(op.push_log([x], i/25)[0], y, atol=1e-12)
    constant = FractionalMemory()
    for i in range(200):
        np.testing.assert_allclose(constant.push([.07, .04], i/25), [.07, .04], atol=1e-14)
    assert len(constant.times) <= 27


def test_causality_missing_data_and_qc_resets():
    rng = np.random.default_rng(42)
    sequence = np.exp(rng.normal(-3, .1, (60, 3)))
    a = FractionalMemory(); b = FractionalMemory()
    full = [a.push(k, i/25) for i, k in enumerate(sequence)]
    prefix = [b.push(k, i/25) for i, k in enumerate(sequence[:20])]
    np.testing.assert_array_equal(full[:20], prefix)
    k = sequence[0].copy(); k[0] = np.nan
    assert np.isnan(a.push(k, 2.4)[0])
    out = a.push(sequence[1], 2.44)
    np.testing.assert_allclose(out[0], sequence[1, 0], atol=1e-14)
    np.testing.assert_allclose(a.push(sequence[2], 2.48, 'motion'), sequence[2])
    np.testing.assert_allclose(a.push(sequence[3], 3.), sequence[3])
    with pytest.raises(ValueError): a.push(sequence[3], 3.)


def test_step_is_bounded_and_noise_matched_reference_has_unit_dc_gain():
    op = FractionalMemory()
    for i in range(200):
        y = op.push_log([float(i >= 40)], i/25)[0]
        assert -1e-12 <= y <= 1+1e-12
    tau, variance, dc = matched_ema_tau()
    assert tau > 0 and 0 < variance < 1
    np.testing.assert_allclose(dc, 1., atol=1e-10)


def test_noise_matching_impulse_response_agrees_with_actual_recurrence():
    op = FractionalMemory()
    response=[]
    for i in range(1200):
        y=op.push_log([float(i==50)], i/25)[0]
        if i>=50:response.append(y)
    _, variance, dc = matched_ema_tau()
    np.testing.assert_allclose(np.sum(response), dc, atol=1e-10)
    np.testing.assert_allclose(np.sum(np.square(response)), variance, atol=1e-10)
