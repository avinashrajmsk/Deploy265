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

## Test
```bash
python client_test.py https://<your-modal-url> svara_<your_api_key>
```
