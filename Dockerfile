# Main application image: FastAPI backend + Streamlit UI + clip pipeline.
# (Speaker diarization needs a conflicting torch build and runs as a separate
# service — see docs/deployment.md. Without it, diarization is skipped.)
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf

# ffmpeg is required for audio extraction and clip rendering.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the CPU build of torch explicitly (the default Linux wheel is CUDA and
# multi-GB), then the rest of the requirements (torch is already satisfied).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000 8501

# Default to the async API; the UI runs as a second compose service.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
