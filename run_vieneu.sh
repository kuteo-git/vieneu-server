#!/bin/zsh
# The one VieNeu instance, on :8002, for the voice assistant, Home Assistant and film narration.
#
# It runs the "Trúc Ly Nam" model: VieNeu v3 Turbo with a LoRA fine-tuned on VieNeu v3.0.5's
# "Trúc Ly" (a southern voice that 3.x no longer ships, and that zero-shot cloning could not
# reproduce), merged into upstream's ONNX graphs. Training lives in
# /Volumes/Data2/git/VieNeu-TTS-upstream (branch mps-train, finetune/trucly/).
# The model keeps the 25 preset voices, so one process speaks every voice: ~1.1 GB, where the
# base model beside it, a narration copy and a cloned voice took 5.5 GB (2026-12-05).
# Fallback if the ONNX graphs misbehave: source .venv-trucly (requirements-trucly.txt), set
# VIENEU_BACKEND=pytorch VIENEU_DEVICE=mps and drop VIENEU_ONNX_DIR -- same voice, ~2.5x slower.
cd "$(dirname "$0")"
source .venv/bin/activate
export VIENEU_MODE=v3turbo
export VIENEU_BACKEND=onnx
export VIENEU_BACKBONE_REPO="$PWD/models/vieneu-trucly-nam"       # merged model: voices_v3_turbo.json, speaker encoder (gitignored)
export VIENEU_ONNX_DIR="$VIENEU_BACKBONE_REPO/onnx"                # its weights in upstream's ONNX graphs
export VIENEU_VOICE="Trúc Ly Nam"                                  # the assistant's voice; Home Assistant and narration name theirs per request
export VIENEU_FALLBACK_VOICE="Trúc Ly Nam"
export VIENEU_VOICE_REFS_DIR="$PWD/models/voice-refs-none"        # no clones: enrolling one loads an encoder worth ~1 GB
export VIENEU_PORT=8002
export VIENEU_MAX_CHARS=80                                         # one engine pass at most 80 chars: a 25 s narration line in one pass grew the process to 3.4 GB for good, 80 keeps it near 2 GB
export VIENEU_BOOST_DB=2.5                                         # lowered from 3.0 on 2026-07-25: the R1's amplifier crackled at 3.0/3.5 with a clean WAV
export VIENEU_PITCH=1.0
export VIENEU_EQ_HIGH_DB=9                                         # +9dB high shelf: v3.0.5's Trúc Ly, and so the LoRA, is ~10dB dull above 4kHz. +12 sounded too bright on the robot (2026-10-11); +9 measures level with the presets
export VIENEU_EQ_HIGH_HZ=3000
exec python vieneu_server.py
