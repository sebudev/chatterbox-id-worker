"""
handler.py — Runpod Serverless handler untuk Chatterbox-TTS-Indonesian.

Input:
  text            wajib
  reference_audio base64 (wav/mp3) — opsional, untuk voice cloning
  reference_text  transkrip audio referensi — sangat disarankan
  exaggeration    0.5 (default)
  cfg_weight      0.5 (default)

Output: {"audio_base64": "...", "format": "wav", "sr": 24000, "ms": 1234}
"""

import base64
import io
import os
import re
import tempfile
import threading
import time

import runpod
import soundfile as sf
import torch
from chatterbox.tts import ChatterboxTTS
from safetensors.torch import load_file

CKPT = os.getenv("CB_CKPT", "/app/models/t3_cfg.safetensors")
LOAD_FULL = os.getenv("CB_LOAD_FULL", "0") == "1"
MAX_CHARS = int(os.getenv("CB_MAX_CHARS", "280"))
SILENCE = float(os.getenv("CB_SILENCE", "0.15"))

_lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is not None:
        return _model
    t0 = time.time()
    m = ChatterboxTTS.from_pretrained(device="cuda")
    if os.path.exists(CKPT):
        state = load_file(CKPT, device="cpu")
        m.t3.load_state_dict(state)
        print(f"t3 checkpoint dimuat: {len(state)} tensor", flush=True)
    if LOAD_FULL:
        # beberapa fine-tune ikut mengubah vocoder/encoder; ini butuh file tambahan
        for name, attr in (("s3gen.safetensors", "s3gen"), ("ve.safetensors", "ve")):
            path = os.path.join(os.path.dirname(CKPT), name)
            if os.path.exists(path) and hasattr(m, attr):
                getattr(m, attr).load_state_dict(load_file(path, device="cpu"))
                print(f"{attr} checkpoint dimuat dari {name}", flush=True)
    m.t3.to("cuda").eval()
    torch.cuda.empty_cache()
    _model = m
    print(f"model siap dalam {time.time() - t0:.1f}s, sr={m.sr}", flush=True)
    return m


def chunk(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    out, cur = [], ""
    for part in parts:
        if len(cur) + len(part) + 1 <= MAX_CHARS:
            cur = f"{cur} {part}".strip()
        else:
            if cur:
                out.append(cur)
            cur = part
    if cur:
        out.append(cur)
    return out or [text[:MAX_CHARS]]


def synth(text: str, ref_path: str | None, exaggeration: float, cfg_weight: float):
    m = get_model()
    pieces = []
    with _lock, torch.inference_mode():
        for part in chunk(text):
            wav = m.generate(
                part,
                audio_prompt_path=ref_path,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
            pieces.append(wav.detach().cpu())
            if SILENCE:
                pieces.append(torch.zeros((1, int(m.sr * SILENCE))))
    audio = torch.cat(pieces, dim=-1).squeeze(0).float().numpy()
    buf = io.BytesIO()
    sf.write(buf, audio, m.sr, format="WAV")
    return buf.getvalue(), m.sr


def handler(job):
    t0 = time.time()
    inp = job.get("input") or {}
    text = (inp.get("text") or inp.get("input") or "").strip()
    if not text:
        return {"error": "text wajib"}
    if len(text) > 4000:
        return {"error": "text maksimum 4000 karakter"}

    exaggeration = float(inp.get("exaggeration", 0.5))
    cfg_weight = float(inp.get("cfg_weight", 0.5))

    ref_path = None
    tmp_ref = None
    if inp.get("reference_audio"):
        try:
            raw = inp["reference_audio"]
            if isinstance(raw, list):
                raw = raw[0]
            data = base64.b64decode(raw)
            tmp_ref = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_ref.write(data)
            tmp_ref.close()
            ref_path = tmp_ref.name
        except Exception as exc:  # noqa: BLE001
            return {"error": f"reference_audio tidak terbaca: {exc}"}

    try:
        audio_bytes, sr = synth(text, ref_path, exaggeration, cfg_weight)
    finally:
        if tmp_ref and os.path.exists(tmp_ref.name):
            os.unlink(tmp_ref.name)

    return {
        "audio_base64": base64.b64encode(audio_bytes).decode(),
        "format": "wav",
        "sr": sr,
        "ms": int((time.time() - t0) * 1000),
        "chars": len(text),
        "chunks": len(chunk(text)),
    }


if __name__ == "__main__":
    print("memanaskan model…", flush=True)
    get_model()
    runpod.serverless.start({"handler": handler})
