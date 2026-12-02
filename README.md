# Chatterbox-TTS-Indonesian — Runpod Serverless Worker

Worker QUEUE-mode untuk `grandhigh/Chatterbox-TTS-Indonesian` dengan voice cloning.
Checkpoint di-bake saat build, jadi cold start tidak mengunduh apa pun.

Model: Apache-2.0 · base Chatterbox oleh Resemble AI (MIT).

## Deploy (2 langkah manual, sekali)

1. **Push folder ini ke GitHub** (repo baru, publik atau privat):
   ```bash
   cd deploy/chatterbox-worker
   git init -b main
   git add . && git commit -m "chatterbox-id worker"
   git remote add origin git@github.com:sebudev/chatterbox-id-worker.git
   git push -u origin main
   ```
2. **Console Runpod → New Endpoint → GitHub**, pilih repo itu.
   Image akan dibangun di sisi Runpod (image ±9 GB, tidak memakai disk lokal).

Setelah itu endpoint-nya bisa diperbarui lewat:

```bash
curl -X PATCH https://api.runpod.io/v2/serverless/<id> \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"image":"<image-hasil-build>"}'
```

## Input

```json
{
  "input": {
    "text": "Bismillah. Hari ini Rafi belajar wudu.",
    "reference_audio": "<base64 wav/mp3>",
    "reference_text": "transkrip audio referensi",
    "exaggeration": 0.5,
    "cfg_weight": 0.5
  }
}
```

`reference_audio` opsional. Tanpa itu, dipakai suara default fine-tune.

## Output

```json
{ "audio_base64": "…", "format": "wav", "sr": 24000, "ms": 12345 }
```

## Catatan

- Chunking 280 karakter per potongan, digabung dengan jeda 150 ms.
- Model diserialisasi dengan `threading.Lock` — satu GPU tidak aman untuk paralel.
- Kalau suara terdengar setengah Inggris, berarti `s3gen`/`ve` di fine-tune ikut
  berubah: set `CB_LOAD_FULL=1` supaya seluruh checkpoint dimuat, bukan hanya `t3`.
