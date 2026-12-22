# vieneu-server

Vietnamese text to speech over HTTP, built on [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS).
It speaks OpenAI's audio API, so anything that can call OpenAI's text to speech can use it by
changing the URL:

```sh
curl -s http://localhost:8002/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input": "Chào cả nhà, hôm nay trời mát.", "voice": "Trúc Ly"}' -o hello.wav
```

It runs VieNeu v3 Turbo on the ONNX engine, on the CPU, with no PyTorch. On an M-series Mac a
sentence for a voice assistant takes 0.2 to 0.5 seconds.

## What it does to the text

The model reads what it is given, so the server fixes text that reads badly before the model sees
it:

- Abbreviations and units become words: `UBND` is "Ủy ban nhân dân", `35°C` is "35 độ C".
- A word in capitals is written in lower case with a capital first letter, which the model reads
  as a word instead of spelling it.
- Chinese characters are removed. A model upstream of this one sometimes slips them in, and VieNeu
  cannot speak them.
- The emotion tags `[cười]`, `[thở dài]` and `[hắng giọng]` (a laugh, a sigh, clearing the throat)
  get back the bracket an LLM left off, so the model hears the sound and does not read the word.

The audio is then trimmed of silence, levelled, and optionally boosted, brightened and pitched (see
the settings below). Empty text after all that is answered with 150 ms of silence.

## API

| Request | Answer |
|---|---|
| `POST /v1/audio/speech` `{input, voice?, instructions?, response_format?, stream_format?}` | WAV. `instructions` is the reading style: `natural`, `storytelling` or `news`. `stream_format: "audio"` sends the audio as it is made, the first of it in about 0.1 s, under a header that names no length; without it the WAV comes whole with exact lengths, the same samples. `response_format` other than `wav` is refused with 400, as is an empty `input` or another `stream_format` |
| `GET /health` | the default voice, every voice, the remote voices |
| `GET /voice` | the default voice and the list |
| `POST /voice?name=<voice>` | changes the default voice until the server restarts |

A voice name is matched loosely: `thuc doan` finds `Thục Đoan (nữ miền Bắc)`. An unknown voice is
spoken in `VIENEU_FALLBACK_VOICE` rather than refused.

## Voices

- The 20 voices VieNeu ships.
- Clones. Every `voice-refs/<name>.wav` is enrolled when the server starts, as the voice `<name>`.
  A clip of 3 to 8 seconds of one person is enough; [voice-refs/README.md](voice-refs/README.md)
  explains how to choose it. The clips are not in this repository: a clone is somebody's voice.
- Remote voices. `VIENEU_REMOTE_VOICES="Name=http://127.0.0.1:8015"` sends requests for that
  voice to another instance that speaks it (a fine-tuned model, say), and speaks them in the
  default voice if that instance does not answer.

## Who uses it

[robot-esp32](https://github.com/kuteo-git/robot-esp32), a Vietnamese voice assistant server,
speaks every reply through `:8002`. Home Assistant can use it as an OpenAI-shaped text to speech
service for announcements. Nothing here depends on either.

## Install

Python 3.12, macOS or Linux.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python vieneu_server.py          # port 8002, voice VIENEU_VOICE
```

The first start downloads the model from Hugging Face.

`run_vieneu.sh` is the instance one household runs on `:8002`, kept running by launchd. It speaks
for a voice assistant, Home Assistant and film narration. It loads "Trúc Ly Nam", a LoRA fine-tune
merged into VieNeu's ONNX graphs (weights in `models/vieneu-trucly-nam`, not in this repository),
which still carries every preset voice. One process with no clones takes about 1.1 GB. A cloned
voice loads an encoder worth about 1 GB more, and each extra instance costs its own model.

## Settings

All are environment variables.

| Variable | Default | |
|---|---|---|
| `VIENEU_PORT` | `8002` | |
| `VIENEU_VOICE` | `Lê Yến` | the voice when a request names none |
| `VIENEU_FALLBACK_VOICE` | `Thục Đoan` | for a voice that cannot be found |
| `VIENEU_VOICE_REFS_DIR` | `voice-refs` | the clips to clone |
| `VIENEU_REMOTE_VOICES` | | `Name=http://host:port`, comma separated |
| `VIENEU_REMOTE_TIMEOUT` | `20` | seconds |
| `VIENEU_MODE` | `v3turbo` | VieNeu's mode |
| `VIENEU_BACKEND`, `VIENEU_DEVICE` | the package's | `pytorch` and `mps` run PyTorch weights (`requirements-trucly.txt`) |
| `VIENEU_BACKBONE_REPO`, `VIENEU_ONNX_DIR` | the package's | a fine-tuned model |
| `VIENEU_BOOST_DB` | `3.5` | gain, its peaks bent under the ceiling |
| `VIENEU_PEAK` | `0.97` | the ceiling, of full scale |
| `VIENEU_EQ_HIGH_DB`, `VIENEU_EQ_HIGH_HZ` | `0`, `3000` | a high shelf, for a dull voice |

## Tests

```sh
.venv/bin/pip install pytest
.venv/bin/python -m pytest
```

They start the server as a subprocess with a fake `vieneu` package (`tests/fakes/vieneu`), which
writes down the text each request reached the model with and answers a tone, and call it over HTTP.
No model is loaded.
