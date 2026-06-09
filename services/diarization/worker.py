"""Speaker-diarization worker — runs in the *isolated* diarization venv.

This script is intentionally standalone: it is never imported by the main
application. The main app invokes it as a subprocess so that pyannote/torch
(which need an older, conflicting torch build) stay completely isolated from the
main environment.

Usage::

    python worker.py <wav_path>

Reads ``HF_TOKEN`` from the environment. On success prints a single JSON object
to stdout::

    {"turns": [[start_seconds, end_seconds, "SPEAKER_00"], ...]}

On failure prints ``{"error": "..."}`` and exits non-zero. All library logging
is redirected to stderr so stdout contains only the JSON result.
"""

import contextlib
import json
import os
import sys

DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"


def _run(wav_path: str) -> dict:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        return {"error": "HF_TOKEN is not set in the environment."}
    if not os.path.exists(wav_path):
        return {"error": f"Audio file not found: {wav_path}"}

    # PyTorch 2.6 flipped torch.load's default to weights_only=True, which breaks
    # pyannote 3.x checkpoint loading (pytorch-lightning even passes it
    # explicitly). The checkpoints come from the official pyannote HF repos
    # (fetched with the user's token), so forcing the old behaviour here is safe
    # and scoped to this isolated worker. We override both the public alias and
    # the underlying implementation, and force the value rather than defaulting
    # it (callers pass weights_only=True explicitly).
    import torch
    import torch.serialization

    _original_load = torch.serialization.load

    def _load_full(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_load(*args, **kwargs)

    torch.serialization.load = _load_full
    torch.load = _load_full

    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=token)
    if pipeline is None:
        return {
            "error": (
                "Pipeline failed to load. Accept the terms for "
                "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0, "
                "and check that HF_TOKEN is a valid read token."
            )
        }

    try:
        import torch

        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    annotation = pipeline(wav_path)
    turns = [
        [float(turn.start), float(turn.end), str(speaker)]
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    return {"turns": turns}


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "usage: worker.py <wav_path>"}))
        return 2

    real_stdout = sys.stdout
    try:
        # Keep library logging/progress off stdout so it stays pure JSON.
        with contextlib.redirect_stdout(sys.stderr):
            result = _run(sys.argv[1])
    except Exception as exc:  # noqa: BLE001 - report any failure as JSON
        result = {"error": f"{type(exc).__name__}: {exc}"}

    print(json.dumps(result), file=real_stdout)
    return 0 if "turns" in result else 1


if __name__ == "__main__":
    sys.exit(main())
