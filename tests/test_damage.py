import numpy as np

from damage.miner import damage
from data.runs import SAMPLE_RATE


def test_slow_sine_gives_cycle_count_times_range_to_the_m():
    """A 0.5 Hz sine of amplitude A ppm passes the low-pass unchanged: 50 cycles of range 2 A x 0.21 MPa."""
    t = np.arange(int(100 * SAMPLE_RATE)) / SAMPLE_RATE
    A = 100.0
    d3, d5 = damage(A * np.sin(2 * np.pi * 0.5 * t), fc=5)
    stress_range = 2 * A * 0.21
    assert abs(d3 / (50 * stress_range ** 3) - 1) < 0.01
    assert abs(d5 / (50 * stress_range ** 5) - 1) < 0.02


def test_range_gate_at_5_ppm():
    """Cycles of 6 ppm range count in full and cycles of 4.8 ppm range do not count at all. The 6 ppm sine counts its
    49.5 full cycles; its two end half-cycles, of half the range, fall below the gate."""
    t = np.arange(int(100 * SAMPLE_RATE)) / SAMPLE_RATE
    d3, d5 = damage(3.0 * np.sin(2 * np.pi * 0.5 * t), fc=5)
    stress_range = 6.0 * 0.21
    assert abs(d3 / (49.5 * stress_range ** 3) - 1) < 0.001
    assert abs(d5 / (49.5 * stress_range ** 5) - 1) < 0.002
    assert damage(2.4 * np.sin(2 * np.pi * 0.5 * t), fc=5) == (0.0, 0.0)
