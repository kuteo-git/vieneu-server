"""The codec runs a window of frames at a time, carrying its state from one window to the next."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import codec_windows


class StreamingCodec:
    """Turns each frame into its first code, and counts the windows it is handed."""
    sess_codec_step = object()
    _codec_stream_spec = {}

    def __init__(self):
        self.windows = []

    def _stream_new_state(self):
        return {"frames_seen": 0}

    def _stream_decode(self, frames, state):
        self.windows.append(len(frames))
        state["frames_seen"] += len(frames)
        return frames[:, 0].astype(np.float32)

    def _decode_codes(self, codes):
        raise AssertionError("the whole-utterance decoder must not run")


def test_a_long_utterance_is_decoded_in_windows_into_the_same_audio():
    engine = StreamingCodec()
    codes = np.arange(60 * 16).reshape(60, 16)
    assert codec_windows.install(engine)
    audio = engine._decode_codes(codes)
    assert engine.windows == [25, 25, 10]
    assert audio.tolist() == codes[:, 0].tolist()


def test_an_engine_without_the_streaming_decoder_keeps_its_own():
    class Plain:
        sess_codec_step = None
    assert not codec_windows.install(Plain())
