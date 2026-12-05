"""A stand-in for the vieneu package, so the server's HTTP contract is tested without a model.

Presets are "Thục Đoan (nữ miền Bắc)" and "Trúc Ly". Every infer() is appended as a JSON line to
$FAKE_VIENEU_LOG: the text the engine was given, the voice it spoke, the style and any max_chars. Its audio is a
short 440 Hz tone, so the server's trim, boost and EQ have something to work on. A text containing
"lỗi máy" raises, as a model can.
"""
import json
import math
import os
import struct
import wave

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

    def infer(self, text, voice=None, style=None, max_chars=None):
        if "lỗi máy" in text:
            raise RuntimeError("no speech tokens")
        with open(os.environ["FAKE_VIENEU_LOG"], "a", encoding="utf-8") as fh:
            said = {"text": text, "voice": voice["name"], "codes": voice["codes"], "style": style}
            if max_chars is not None:
                said["max_chars"] = max_chars
            fh.write(json.dumps(said, ensure_ascii=False) + "\n")
        silence = [0.0] * (RATE // 2)
        tone = [0.3 * math.sin(2 * math.pi * 440 * i / RATE) for i in range(RATE // 2)]
        return silence + tone + silence

    def save(self, audio, path):
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(b"".join(struct.pack("<h", int(x * 32767)) for x in audio))
