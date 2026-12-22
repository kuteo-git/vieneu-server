"""The server's own sound on top of the engine's, applied as the audio arrives.

One utterance passes through `Shaper` block by block: the silence around the speech trimmed, a
high shelf, then a boost under a soft ceiling. The whole-file answer is the same blocks joined,
so a streamed answer and a whole one are the same samples.

Every stage is causal or carries its own lookahead: the shelf was an FFT over the whole
utterance, which no stream can do, and is now a linear-phase FIR with the same response whose
delay is taken back out, so the output lines up with the input sample for sample.
"""
import numpy as np


class Trim:
    """Silence before the first sound and after the last cut to `keep` samples.

    VieNeu v3 now and then trails off into seconds of silence after an emotion tag; a speaker
    waiting that out sounds broken. What is quiet after the last loud sample is held back until
    either more speech arrives (it was a pause, sent whole) or the utterance ends (cut).
    """

    def __init__(self, rate, keep_ms=180, threshold=0.012):
        self.keep = int(rate * keep_ms / 1000)
        self.level = threshold * 32768.0
        self.started = False
        self.before = np.zeros(0, np.int16)
        self.held = np.zeros(0, np.int16)

    def push(self, x):
        loud = np.flatnonzero(np.abs(x.astype(np.float32)) > self.level)
        if not self.started:
            if loud.size == 0:
                self.before = np.concatenate([self.before, x])[-self.keep:] if self.keep else x[:0]
                return x[:0]
            self.started = True
            lead = np.concatenate([self.before, x[:loud[0]]])[-self.keep:] if self.keep else x[:0]
            self.before = x[:0]
            return np.concatenate([lead, self._after_start(x[loud[0]:], loud - loud[0])])
        return self._after_start(x, loud)

    def _after_start(self, x, loud):
        if loud.size == 0:
            self.held = np.concatenate([self.held, x])
            return x[:0]
        out = np.concatenate([self.held, x[:loud[-1] + 1]])
        self.held = x[loud[-1] + 1:]
        return out

    def finish(self):
        # The whole-file trim this replaced kept keep-1 samples after the last loud one.
        return self.held[:max(0, self.keep - 1)] if self.started else self.before


def shelf_taps(rate, gain_db, corner_hz, taps=511):
    """A linear-phase FIR whose gain is `gain_db / (1 + (corner/f)^2)` dB at frequency f."""
    n = 1 << 14
    f = np.fft.rfftfreq(n, 1.0 / rate)
    f[0] = 1e-3
    response = 10.0 ** ((gain_db / (1.0 + (corner_hz / f) ** 2)) / 20.0)
    impulse = np.fft.irfft(response, n)
    half = taps // 2
    h = np.concatenate([impulse[-half:], impulse[:half + 1]])
    return h * np.kaiser(taps, 8.0)


# The whole-file shelf scaled each utterance back to its old peak, by -0.2 to -2.4 dB as one
# sample happened to fall (median -0.82 dB over 24 utterances, two voices, 2026-12-22). A
# stream cannot know its peak in advance, so the shelf gives a fixed dB back instead, the level
# no longer moving with one sample. -1.0 rather than the median: against the old chain the
# level is -0.33 dB at the median, and the limiter takes as few samples as it does today
# (median 0.02-0.03%), where -0.8 sent more peaks into it than the boost that crackled on the R1.
SHELF_MAKEUP_DB = -1.0


class Shelf:
    """The high shelf, streamed: convolution with the input kept from block to block."""

    def __init__(self, rate, gain_db, corner_hz):
        self.h = shelf_taps(rate, gain_db, corner_hz) * 10.0 ** (SHELF_MAKEUP_DB / 20.0)
        self.tail = np.zeros(self.h.size - 1, np.float64)
        self.delay = self.h.size // 2

    def push(self, x):
        if x.size == 0:
            # np.convolve swaps its operands when the signal is the shorter one.
            return x[:0]
        y = self._convolve(x.astype(np.float64))
        drop = min(self.delay, y.size)
        self.delay -= drop
        return _pcm16(y[drop:])

    def _convolve(self, x):
        joined = np.concatenate([self.tail, x])
        self.tail = joined[-(self.h.size - 1):]
        return np.convolve(joined, self.h, mode="valid")

    def finish(self):
        return self.push(np.zeros(self.h.size // 2, np.int16))


def boost(x, gain_db, peak):
    """Gain, then the peaks above a late knee bent under the ceiling (tanh): louder without
    clipping, which the R1's amplifier turns into crackle."""
    if gain_db <= 0 or x.size == 0:
        return x
    s = x.astype(np.float32) * np.float32(10.0 ** (gain_db / 20.0))
    ceil = peak * 32767.0
    knee = 0.92 * ceil
    a = np.abs(s)
    over = a > knee
    s[over] = np.sign(s[over]) * (knee + (ceil - knee) * np.tanh((a[over] - knee) / (ceil - knee)))
    return np.clip(s, -ceil, ceil).astype(np.int16)


def _pcm16(y):
    return np.clip(y, -32768, 32767).astype(np.int16)


def pcm16(audio):
    """The engine's float samples as 16-bit PCM, as its own WAV writer quantises them."""
    return np.clip(np.round(np.asarray(audio, np.float64) * 32767.0), -32768, 32767).astype(np.int16)


class Shaper:
    """Trim, shelf and boost over one utterance, fed the engine's blocks as they come."""

    def __init__(self, rate, *, eq_db, eq_hz, boost_db, peak):
        self.trim = Trim(rate)
        self.shelf = Shelf(rate, eq_db, eq_hz) if abs(eq_db) >= 0.1 else None
        self.boost_db, self.peak = boost_db, peak

    def push(self, block):
        return self._after_trim(self.trim.push(block))

    def finish(self):
        out = self._after_trim(self.trim.finish())
        if self.shelf is not None:
            out = np.concatenate([out, boost(self.shelf.finish(), self.boost_db, self.peak)])
        return out

    def _after_trim(self, x):
        if self.shelf is not None:
            x = self.shelf.push(x)
        return boost(x, self.boost_db, self.peak)
