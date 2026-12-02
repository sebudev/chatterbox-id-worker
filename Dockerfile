FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    CB_CKPT=/app/models/t3_cfg.safetensors \
    TRANSFORMERS_CACHE=/app/hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libsndfile1 git git-lfs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# versi yang cocok dengan checkpoint fine-tune (lihat model card)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "chatterbox-tts==0.1.1" && \
    pip install --no-cache-dir -U ml_dtypes && \
    pip install --no-cache-dir "transformers==4.44.2" "peft==0.11.1" && \
    pip install --no-cache-dir runpod soundfile safetensors huggingface_hub

# checkpoint fine-tune di-bake: cold start tidak perlu unduh 2.1 GB
RUN mkdir -p /app/models && \
    python -c "from huggingface_hub import hf_hub_download as d; \
d(repo_id='grandhigh/Chatterbox-TTS-Indonesian', filename='t3_cfg.safetensors', local_dir='/app/models')" && \
    ls -lh /app/models

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
