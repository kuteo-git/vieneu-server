"""Decode codec frames a window at a time instead of in one pass.

The vieneu ONNX engine decodes a whole utterance with moss_audio_tokenizer_decode_full, whose
memory grows faster than the audio and is kept by ONNX Runtime afterwards: 40 s of audio took
the process to 28.7 GB. The same package ships the streaming decoder (decode_step); fed the same
frames in windows with one carried state, it gives the same samples (max difference 0.0,
measured 2026-12-05) and stays near 1.4 GB.
"""
import numpy as np

WINDOW_FRAMES = 25   # 2 s of audio per decode_step call


def decode_in_windows(engine, codes, window=WINDOW_FRAMES):
    """Audio for ``codes`` (T, n_vq) through the engine's streaming decoder."""
    codes = np.asarray(codes)
    state = engine._stream_new_state()
    pieces = [engine._stream_decode(codes[i:i + window], state) for i in range(0, len(codes), window)]
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def install(engine):
    """Route the engine's whole-utterance decode through the windowed one. Returns whether it
    could: only the ONNX engine with its streaming decoder loaded has the parts."""
    if getattr(engine, "sess_codec_step", None) is None or getattr(engine, "_codec_stream_spec", None) is None:
        return False
    engine._decode_codes = lambda codes: decode_in_windows(engine, codes)
    return True
