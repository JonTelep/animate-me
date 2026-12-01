import numpy as np

from animate_me.smooth import OneEuroFilter, smooth_sequence


def test_constant_signal_is_unchanged():
    filt = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.0)
    for _ in range(8):
        assert np.allclose(filt(np.array([1.0, -2.0])), [1.0, -2.0])


def test_step_moves_toward_target_without_overshoot():
    filt = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.0)
    values = [float(filt(np.array([0.0]))[0])]
    for _ in range(40):
        values.append(float(filt(np.array([1.0]))[0]))
    assert values[0] == 0.0
    assert all(values[index] <= values[index + 1] + 1e-9 for index in range(len(values) - 1))
    assert values[-1] > 0.5
    assert values[-1] <= 1.0


def test_sequence_keeps_shape():
    data = np.ones((6, 33, 3))
    smoothed = smooth_sequence(data, fps=30.0)
    assert smoothed.shape == data.shape
    assert np.allclose(smoothed, 1.0)
