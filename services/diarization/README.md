# Speaker-diarization service (isolated)

Speaker diarization (pyannote.audio) runs in its **own virtual environment**,
separate from the main app. pyannote 3.x requires an older `torch`/`torchaudio`
than the main project uses, so isolating it as a subprocess worker avoids a
dependency clash while still giving the app "who-said-what" labels.

The main app calls [`worker.py`](worker.py) as a subprocess and reads JSON
speaker turns from its stdout. If this environment is not set up (or `HF_TOKEN`
is missing), the app simply skips diarization — nothing else breaks.

## One-time setup

1. **HuggingFace token & model terms** (free):
   - Create a read token: https://huggingface.co/settings/tokens
   - Accept the terms on both gated models (instant):
     - https://huggingface.co/pyannote/speaker-diarization-3.1
     - https://huggingface.co/pyannote/segmentation-3.0
   - Put `HF_TOKEN=hf_...` in the project's `.env`.

2. **Create the isolated venv and install deps** (from the repo root):

   ```bash
   python -m venv services/diarization/.venv
   services/diarization/.venv/Scripts/python -m pip install -r services/diarization/requirements.txt   # Windows
   # or: services/diarization/.venv/bin/python -m pip install -r services/diarization/requirements.txt  # macOS/Linux
   ```

The main app auto-discovers `services/diarization/.venv`. To point at a
different interpreter, set `DIARIZATION_PYTHON=/path/to/python`.

## Manual test

```bash
HF_TOKEN=hf_... services/diarization/.venv/Scripts/python services/diarization/worker.py path/to/audio.wav
# -> {"turns": [[0.5, 4.2, "SPEAKER_00"], ...]}
```
