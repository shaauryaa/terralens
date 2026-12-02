# TerraLens web app for a Hugging Face Docker Space (free CPU basic: 2 vCPU, 16 GB RAM).
# Build context = the folder written by scripts/build_space.py (app/, terralens/, requirements.txt).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONPATH=/home/user/app \
    TERRALENS_THREADS=2
# TERRALENS_THREADS=2 matches the free Space (2 vCPU) and the 2-thread delivery check; inside a container the
# visible core count can be the host's, which would oversubscribe the 2 vCPU. A Space variable overrides it.

# Hugging Face Spaces run the container as user 1000.
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user terralens ./terralens

USER user
EXPOSE 7860
# The model (TERRALENS_MODEL, a Hub repo id or comma-separated ids) is set as a Space variable.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
