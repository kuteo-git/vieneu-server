"""vieneu_server.py over HTTP, as its callers use it, with tests/fakes/vieneu in place of the model."""
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave

import pytest

ROOT = Path(__file__).resolve().parent.parent
FAKES = Path(__file__).resolve().parent / "fakes"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, tmp, **env):
        self.port = _free_port()
        self.log = tmp / f"engine-{self.port}.jsonl"
        self.log.touch()
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "vieneu_server.py")], cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(FAKES), "FAKE_VIENEU_LOG": str(self.log),
                 "VIENEU_PORT": str(self.port), "VIENEU_VOICE_REFS_DIR": str(tmp / "no-refs"), **env},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                self.get("/health")
                return
            except (urllib.error.URLError, ConnectionError):
                assert self.proc.poll() is None, self.proc.stdout.read().decode()
                time.sleep(0.1)
        raise TimeoutError("server did not start")

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as r:
            return json.load(r)

    def post(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else b""
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.headers.get("content-type"), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("content-type"), e.read()

    def speak(self, **body):
        return self.post("/v1/audio/speech", body)

    def spoken(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def stop(self):
        self.proc.terminate()
        self.proc.wait(10)


@pytest.fixture
def server(tmp_path):
    s = Server(tmp_path, VIENEU_VOICE="Trúc Ly")
    yield s
    s.stop()


def _seconds(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def test_text_is_spoken_as_wav_in_the_default_voice(server):
    status, kind, body = server.speak(input="Xin chào cả nhà")
    assert (status, kind) == (200, "audio/wav")
    assert body[:4] == b"RIFF"
    assert server.spoken()[-1] == {"text": "Xin chào cả nhà", "voice": "Trúc Ly", "codes": "trucly", "style": None}


def test_the_silence_around_speech_is_trimmed(server):
    _, _, body = server.speak(input="Xin chào")
    assert _seconds(body) < 1.0  # the fake's half second of silence on each side is mostly gone


def test_a_voice_named_loosely_finds_its_preset(server):
    server.speak(input="Chào", voice="thuc doan")
    assert server.spoken()[-1]["voice"] == "Thục Đoan (nữ miền Bắc)"


def test_an_unknown_voice_falls_back_rather_than_failing(server):
    status, _, _ = server.speak(input="Chào", voice="Không Có")
    assert status == 200
    assert server.spoken()[-1]["voice"] == "Thục Đoan (nữ miền Bắc)"


def test_instructions_choose_the_reading_style(server):
    server.speak(input="Tin sáng nay", instructions="news")
    assert server.spoken()[-1]["style"] == "tin_tuc"


@pytest.mark.parametrize("said, engine_hears", [
    ("[cười Vui quá", "[cười] Vui quá"),
    ("UBND phường họp", "Ủy ban nhân dân phường họp"),
    ("Trời 35°C", "Trời 35 độ C"),
    ("HÔM NAY mưa", "Hôm Nay mưa"),
    ("Chào 你好 nhé", "Chào nhé"),
])
def test_text_is_made_readable_before_the_engine_hears_it(server, said, engine_hears):
    server.speak(input=said)
    assert server.spoken()[-1]["text"] == engine_hears


def test_empty_input_is_refused_in_words(server):
    status, kind, body = server.speak(text="sent under the wrong key")
    assert status == 400
    assert json.loads(body)["error"]["param"] == "input"
    assert server.spoken() == []


def test_a_format_other_than_wav_is_refused(server):
    status, _, body = server.speak(input="Chào", response_format="mp3")
    assert status == 400
    assert "wav" in json.loads(body)["error"]["message"]


def test_text_the_engine_cannot_speak_answers_silence(server):
    status, kind, body = server.speak(input="lỗi máy rồi")
    assert (status, kind) == (200, "audio/wav")
    assert _seconds(body) < 0.2


def test_the_default_voice_changes_at_runtime(server):
    assert server.get("/voice")["voice"] == "Trúc Ly"
    status, _, body = server.post("/voice?name=Th%E1%BB%A5c%20%C4%90oan%20(n%E1%BB%AF%20mi%E1%BB%81n%20B%E1%BA%AFc)")
    assert json.loads(body)["ok"]
    server.speak(input="Chào")
    assert server.spoken()[-1]["voice"] == "Thục Đoan (nữ miền Bắc)"
    assert not json.loads(server.post("/voice?name=Nobody")[2])["ok"]


def test_a_cloned_voice_is_enrolled_from_its_clip_and_may_borrow_codes(tmp_path):
    refs = tmp_path / "refs"
    refs.mkdir()
    with wave.open(str(refs / "Bà Ngoại.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000), w.writeframes(b"\0\0" * 2400)
    (refs / "Bà Ngoại.codes-from").write_text("Trúc Ly\n", encoding="utf-8")
    (refs / "Broken.wav").write_bytes(b"not audio")
    s = Server(tmp_path, VIENEU_VOICE="Bà Ngoại", VIENEU_VOICE_REFS_DIR=str(refs))
    try:
        assert "Bà Ngoại" in s.get("/health")["voices"]
        s.speak(input="Chào cháu")
        assert s.spoken()[-1] == {"text": "Chào cháu", "voice": "Bà Ngoại", "codes": "trucly", "style": None}
    finally:
        s.stop()


def test_a_remote_voice_is_spoken_by_the_instance_that_owns_it(tmp_path):
    owner = Server(tmp_path, VIENEU_VOICE="Trúc Ly")
    front = Server(tmp_path, VIENEU_VOICE="Thục Đoan (nữ miền Bắc)",
                   VIENEU_REMOTE_VOICES=f"Trúc Ly Nam=http://127.0.0.1:{owner.port}")
    try:
        assert front.speak(input="Chào", voice="Trúc Ly Nam")[0] == 200
        assert owner.spoken()[-1]["text"] == "Chào"
        assert front.spoken() == []
        owner.stop()
        assert front.speak(input="Vẫn đọc", voice="Trúc Ly Nam")[0] == 200
        assert front.spoken()[-1]["voice"] == "Thục Đoan (nữ miền Bắc)"
    finally:
        front.stop()


def _arrivals(server, **body):
    """The answer's bytes with the time each read arrived, read as a listener would."""
    req = urllib.request.Request(f"http://127.0.0.1:{server.port}/v1/audio/speech",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    reads = []
    with urllib.request.urlopen(req, timeout=10) as r:
        while chunk := r.read1(65536):
            reads.append((time.monotonic() - t0, chunk))
    return reads


def test_a_streamed_answer_sounds_before_the_engine_has_finished(server):
    reads = _arrivals(server, input="Đọc chậm một câu", stream_format="audio")
    audio_at = [t for t, chunk in reads if chunk[:4] != b"RIFF"]
    assert audio_at, "no audio after the header"
    assert audio_at[0] < reads[-1][0] - 0.5  # the fake engine takes 1.5 s; the first sound comes long before


def test_a_streamed_answer_is_the_same_sound_as_a_whole_one(server):
    streamed = b"".join(chunk for _, chunk in _arrivals(server, input="Xin chào", stream_format="audio"))
    _, _, whole = server.speak(input="Xin chào")
    assert streamed[:4] == b"RIFF" and struct.unpack("<I", streamed[40:44])[0] == 0xFFFFFFFF
    assert struct.unpack("<I", whole[40:44])[0] == len(whole) - 44
    assert streamed[44:] == whole[44:]


def test_a_stream_format_other_than_audio_is_refused(server):
    status, _, body = server.speak(input="Xin chào", stream_format="sse")
    assert status == 400 and b"stream_format" in body


def test_health_is_answered_while_a_line_is_being_made(server):
    import threading
    speaking = threading.Thread(target=server.speak, kwargs={"input": "Đọc chậm một câu"})
    speaking.start()
    time.sleep(0.3)
    t0 = time.monotonic()
    assert server.get("/health")
    assert time.monotonic() - t0 < 0.3
    speaking.join()
