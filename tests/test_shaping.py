"""The server's sound, block by block: the same samples however the engine cuts its audio."""
import numpy as np
import pytest

from shaping import Shaper, Trim, shelf_taps

RATE = 48000


def _speech():
    rng = np.random.default_rng(7)
    quiet = lambda s: np.zeros(int(RATE * s))
    loud = lambda s: rng.choice([-4000.0, 4000.0], int(RATE * s))
    return np.concatenate([quiet(0.5), loud(0.8), quiet(0.2), loud(0.4), quiet(2.0)]).astype(np.int16)


def _shaped(x, block):
    shaper = Shaper(RATE, eq_db=9, eq_hz=3000, boost_db=2.5, peak=0.97)
    return np.concatenate([shaper.push(x[i:i + block]) for i in range(0, x.size, block)] + [shaper.finish()])


@pytest.mark.parametrize("block", [1, 777, 4800, 28800, 10 ** 7])
def test_the_blocks_the_engine_sends_do_not_change_the_sound(block):
    x = _speech()
    assert np.array_equal(_shaped(x, block), _shaped(x, 4800))


def test_silence_is_cut_to_a_breath_at_each_end_and_kept_inside():
    x = _speech()
    trim = Trim(RATE)
    out = np.concatenate([trim.push(x[i:i + 1000]) for i in range(0, x.size, 1000)] + [trim.finish()])
    keep = int(RATE * 0.18)
    assert out.size == int(RATE * (0.8 + 0.2 + 0.4)) + keep + keep - 1


def test_the_shelf_lifts_the_treble_and_leaves_the_low_voice():
    h = shelf_taps(RATE, 9, 3000)
    gain = lambda hz: 20 * np.log10(abs(np.sum(h * np.exp(-2j * np.pi * hz / RATE * np.arange(h.size)))))
    assert abs(gain(200)) < 0.3
    assert abs(gain(3000) - 4.5) < 0.5
    assert abs(gain(12000) - 9 * (1 / (1 + (3000 / 12000) ** 2))) < 0.5
