# Svara TTS on Modal (L4)

Production deployment of `kenpath/svara-tts-v1` on Modal.com.

## Deploy
```bash
pip install modal
modal token set --token-id $MODAL_TOKEN_ID --token-secret $MODAL_TOKEN_SECRET
modal secret create agent_api_key AGENT_API_KEY=svara_xxx
modal secret create hf_token HF_TOKEN=hf_xxx
modal deploy modal_app.py
```

## Endpoints
- `GET  /health` — no auth, returns `{"status":"ok","ready":bool}`
- `POST /warmup` — X-API-Key, blocks until model warm
- `WS   /cold_start_signal` — emits `ringtone_start` then `ready`
- `POST /synthesize` — `{"text":"...","language":"hi"}` → WAV (16kHz mono 16-bit)
- `WS   /stream` — send JSON, receive PCM16 chunks of 1280 bytes (40ms @ 16kHz)

## Audio
- Model output: 24kHz → resampled to 16kHz mono 16-bit PCM (telephony-ready).

## Cold start & CORS
- **CORS**: the FastAPI app enables `CORSMiddleware` so browser preflight
  `OPTIONS /synthesize` requests succeed (previously these returned **405**).
- **Warm container**: `min_containers=1` + `scaledown_window=300` keeps one GPU
  container alive, so normal requests have ~zero cold start.
- **Memory snapshot**: `enable_memory_snapshot=True` with split
  `@modal.enter(snap=True)` (CPU download/build) and `@modal.enter(snap=False)`
  (GPU move + warm inference) cuts the only remaining cold start (after a
  redeploy) drastically.

## Test
```bash
python client_test.py https://<your-modal-url> svara_<your_api_key>
```
