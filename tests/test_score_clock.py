import numpy as np

from rescore.transcriber import score_clock


def entries(times, pitch=60, odds=1.0):
    return [{"start": float(time), "end": float(time + 0.2), "pitch": pitch,
             "odds": odds} for time in times]


def test_linear_interpolation_and_endpoint_extrapolation_are_consistent():
    knots = np.array([0.0, 1.0, 2.0])
    positions = np.array([0.0, 0.5, 1.5])
    values = np.array([-1.0, 0.5, 2.5])
    expected = np.array([-0.5, 0.25, 2.0])
    assert np.allclose(score_clock.interpolate(values, knots, positions), expected)
    beats = np.array([2.0, 2.5, 3.5])
    seconds = np.array([1.75, 2.125, 3.5])
    assert np.allclose(score_clock.beat_seconds(expected, beats), seconds)
    assert np.allclose(score_clock.beat_position(seconds, beats), expected)


def test_retime_scales_quarter_positions_and_extrapolates_endpoints():
    beats = np.array([0.0, 0.5, 1.2, 2.0])
    half_scale = score_clock.retime(beats, 0.5)
    double_scale = score_clock.retime(beats, 2.0)
    assert np.allclose(half_scale, [0.0, 1.2, 2.8])
    assert np.allclose(double_scale, [0.0, 0.25, 0.5, 0.85, 1.2, 1.6, 2.0])


def test_clusters_group_simultaneous_entries_without_chain_merging():
    notes = [
        {"start": 0.0, "odds": 1.0},
        {"start": 0.04, "odds": 0.5},
        {"start": 0.08, "odds": 1.0},
        {"start": 0.08, "odds": 0.5},
    ]
    group, onset, mass = score_clock.clusters(notes, width=0.05)
    assert np.array_equal(group, [0, 0, 1, 1])
    assert np.allclose(onset, [0.02 / 1.5, 0.08])
    assert np.allclose(mass, [1.5, 1.5])


def test_refinement_keeps_noisy_irregular_clock_strictly_ordered():
    rng = np.random.default_rng(142)
    periods = np.array([0.43, 0.61, 0.48, 0.72, 0.51, 0.66, 0.45, 0.59])
    base = np.r_[0.0, np.cumsum(periods)]
    places = rng.choice(np.arange(1, len(base) - 1), size=48)
    fractions = rng.choice([0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1], size=len(places))
    times = base[places] + periods[places] * fractions + rng.normal(0, 0.018, len(places))
    mass = rng.uniform(0.2, 1.5, len(times))
    refined = score_clock.refine(base, times, mass, loops=4)

    assert refined.shape == base.shape
    assert np.isfinite(refined).all()
    assert np.all(np.diff(refined) > 0)


def test_binary_and_triplet_attacks_quantize_on_the_48_tick_grid():
    beats = np.arange(9.0)
    binary_times = np.arange(0.0, 8.0, 0.5)
    binary_ticks, _, _ = score_clock.quantize(entries(binary_times), beats)
    assert binary_ticks.shape == binary_times.shape
    assert np.all(binary_ticks % score_clock.DIV == 0) or np.all(
        binary_ticks % (score_clock.DIV // 2) == 0
    )
    assert np.all((binary_ticks >= 0) & (binary_ticks < (len(beats) - 1) * score_clock.DIV))

    triplet_times = np.array([beat + third / 3 for beat in range(8) for third in range(3)])
    triplet_ticks, _, _ = score_clock.quantize(entries(triplet_times), beats)
    assert triplet_ticks.shape == triplet_times.shape
    assert np.all(triplet_ticks % (score_clock.DIV // 3) == 0)
    assert np.all((triplet_ticks >= 0) & (triplet_ticks < (len(beats) - 1) * score_clock.DIV))
