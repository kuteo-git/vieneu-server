"""A stand-in for the vieneu package, so the server's HTTP contract is tested without a model.

Presets are "Thục Đoan (nữ miền Bắc)" and "Trúc Ly". Every infer_stream() is appended as a JSON
line to $FAKE_VIENEU_LOG: the text the engine was given, the voice it spoke and the style. Its
audio is a short 440 Hz tone in tenth-of-a-second blocks, so the server's trim, boost and EQ have
something to work on. A text containing "lỗi máy" raises, as a model can; one containing "chậm"
takes 50 ms a block, as a real engine takes time.
"""
import json
import math
import os
import time

RATE = 24000


class Vieneu:
    def __init__(self, mode=None, **kwargs):
        self.mode, self.kwargs = mode, kwargs
        self._preset_voices = {
            "Thục Đoan (nữ miền Bắc)": {"name": "Thục Đoan (nữ miền Bắc)", "codes": "doan"},
            "Trúc Ly": {"name": "Trúc Ly", "codes": "trucly"},
        }

    def get_preset_voice(self, name=None):
        if name is None:
            return self._preset_voices["Thục Đoan (nữ miền Bắc)"]
        return self._preset_voices[name]

    def add_voice(self, name, path, denoise=True, description=""):
        with open(path, "rb") as fh:
            if fh.read(4) != b"RIFF":
                raise ValueError("not a wav")
        self._preset_voices[name] = {"name": name, "codes": "own"}

    sample_rate = RATE

    def infer_stream(self, text, voice=None, style=None):
        if "lỗi máy" in text:
            raise RuntimeError("no speech tokens")
        with open(os.environ["FAKE_VIENEU_LOG"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": text, "voice": voice["name"], "codes": voice["codes"],
                                 "style": style}, ensure_ascii=False) + "\n")
        silence = [0.0] * (RATE // 2)
        tone = [0.3 * math.sin(2 * math.pi * 440 * i / RATE) for i in range(RATE // 2)]
        audio = silence + tone + silence
        for i in range(0, len(audio), RATE // 10):
            if "chậm" in text:
                time.sleep(0.05)
            yield audio[i:i + RATE // 10]
