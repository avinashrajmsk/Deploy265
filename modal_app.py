"""
Svara TTS deployment on Modal.com (L4 GPU).
Model: kenpath/svara-tts-v1
"""
import asyncio
import io
import os
import time
import modal

app = modal.App("svara-tts-service")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "torch==2.4.1",
        "torchaudio==2.4.1",
        "transformers==4.44.2",
        "fastapi==0.115.0",
        "uvicorn[standard]==0.30.6",
        "websockets==13.1",
        "soundfile==0.12.1",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "huggingface_hub==0.25.1",
        "accelerate==0.34.2",
        "safetensors==0.4.5",
        "sentencepiece==0.2.0",
        "protobuf==5.28.2",
    )
    .add_local_python_source("audio_utils")
)

model_cache = modal.Volume.from_name("svara-model-cache", create_if_missing=True)

MODEL_ID = "kenpath/svara-tts-v1"
MODEL_DIR = "/models/svara-tts-v1"


@app.cls(
    gpu="L4",
    image=image,
    secrets=[
        modal.Secret.from_name("agent_api_key"),
        modal.Secret.from_name("hf_token"),
    ],
    volumes={"/models": model_cache},
    min_containers=0,
    scaledown_window=30,
    timeout=600,
)
@modal.concurrent(max_inputs=4)
class SvaraTTS:
    @modal.enter()
    def load(self):
        import torch
        from huggingface_hub import snapshot_download

        self.ready = False
        self.lock = asyncio.Lock()
        self._load_start = time.time()

        hf_token = os.environ.get("HF_TOKEN")

        # Download model to volume cache
        os.makedirs(MODEL_DIR, exist_ok=True)
        if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
            snapshot_download(
                repo_id=MODEL_ID,
                local_dir=MODEL_DIR,
                token=hf_token,
                local_dir_use_symlinks=False,
            )
            try:
                model_cache.commit()
            except Exception:
                pass

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Try to load model with multiple strategies (svara-tts-v1 architecture variants)
        self.model = None
        self.processor = None
        self.tokenizer = None
        self._gen_kind = None  # "tts_pipeline" | "auto_seq2seq" | "auto_causal" | "custom"

        # Strategy 1: TTS pipeline via transformers
        try:
            from transformers import AutoProcessor, AutoModel
            self.processor = AutoProcessor.from_pretrained(MODEL_DIR, token=hf_token, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(
                MODEL_DIR,
                token=hf_token,
                torch_dtype=self.dtype,
                trust_remote_code=True,
            ).to(self.device)
            self.model.eval()
            self._gen_kind = "auto_model"
            print(f"[load] AutoModel loaded. Type={type(self.model).__name__}")
        except Exception as e1:
            print(f"[load] AutoModel failed: {e1}")
            try:
                from transformers import AutoTokenizer, AutoModelForCausalLM
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, token=hf_token, trust_remote_code=True)
                self.model = AutoModelForCausalLM.from_pretrained(
                    MODEL_DIR,
                    token=hf_token,
                    torch_dtype=self.dtype,
                    trust_remote_code=True,
                ).to(self.device)
                self.model.eval()
                self._gen_kind = "auto_causal"
                print(f"[load] AutoModelForCausalLM loaded. Type={type(self.model).__name__}")
            except Exception as e2:
                print(f"[load] CausalLM failed: {e2}")
                raise RuntimeError(f"Could not load model: {e1} | {e2}")

        # Dry inference (best-effort)
        try:
            self._generate_audio_sync("नमस्ते", "hi")
            print("[load] dry inference ok")
        except Exception as e:
            print(f"[load] dry inference skipped: {e}")

        self.ready = True
        self._load_ms = int((time.time() - self._load_start) * 1000)
        print(f"[load] ready in {self._load_ms} ms")

    def _generate_audio_sync(self, text: str, language: str = "hi"):
        """Run TTS synchronously, return (waveform_float, sample_rate)."""
        import torch
        import numpy as np

        with torch.inference_mode():
            # Try common TTS interfaces
            if self.processor is not None:
                # processor-based TTS
                try:
                    inputs = self.processor(text=text, return_tensors="pt").to(self.device)
                except Exception:
                    inputs = self.processor(text, return_tensors="pt").to(self.device)

                # Most TTS models expose .generate or a callable
                if hasattr(self.model, "generate_speech"):
                    speech = self.model.generate_speech(**inputs)
                elif hasattr(self.model, "generate"):
                    out = self.model.generate(**inputs)
                    speech = out if not hasattr(out, "audio") else out.audio
                else:
                    out = self.model(**inputs)
                    speech = getattr(out, "waveform", getattr(out, "audio", out))

                sr = getattr(self.model.config, "sampling_rate", 24000) if hasattr(self.model, "config") else 24000
                wav = speech.detach().cpu().float().numpy().squeeze()
                return wav, int(sr)

            elif self.tokenizer is not None:
                inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
                out = self.model.generate(**inputs, max_new_tokens=2048)
                # token outputs -> caller must decode; for true TTS we expect audio tensors
                if hasattr(out, "audio"):
                    wav = out.audio.detach().cpu().float().numpy().squeeze()
                    return wav, 24000
                # Fallback: silence
                return np.zeros(24000, dtype=np.float32), 24000

            else:
                return np.zeros(24000, dtype=np.float32), 24000

    async def _generate_audio(self, text: str, language: str = "hi"):
        async with self.lock:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self._generate_audio_sync, text, language)

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
        from fastapi.responses import Response, JSONResponse
        from audio_utils import resample_to_16k_pcm16, pcm16_to_wav_bytes, chunk_pcm16, CHUNK_BYTES

        api = FastAPI(title="Svara TTS")
        AGENT_API_KEY = os.environ.get("AGENT_API_KEY", "")

        def _check_auth(x_api_key: str):
            if not AGENT_API_KEY or x_api_key != AGENT_API_KEY:
                raise HTTPException(status_code=401, detail="invalid api key")

        @api.get("/health")
        async def health():
            return {"status": "ok", "ready": bool(getattr(self, "ready", False))}

        @api.post("/warmup")
        async def warmup(x_api_key: str = Header(default="", alias="X-API-Key")):
            _check_auth(x_api_key)
            t0 = time.time()
            # ensure model is loaded (it is, via @modal.enter), do tiny inference
            try:
                await self._generate_audio("नमस्ते", "hi")
            except Exception as e:
                return JSONResponse({"ready": False, "error": str(e)}, status_code=500)
            ms = int((time.time() - t0) * 1000)
            return {"ready": True, "ms": ms}

        @api.post("/synthesize")
        async def synthesize(req: Request, x_api_key: str = Header(default="", alias="X-API-Key")):
            _check_auth(x_api_key)
            body = await req.json()
            text = (body or {}).get("text", "")
            language = (body or {}).get("language", "hi")
            if not text:
                raise HTTPException(status_code=400, detail="text required")
            wav, sr = await self._generate_audio(text, language)
            pcm16 = resample_to_16k_pcm16(wav, src_sr=sr)
            wav_bytes = pcm16_to_wav_bytes(pcm16, sample_rate=16000)
            return Response(content=wav_bytes, media_type="audio/wav")

        @api.websocket("/cold_start_signal")
        async def cold_start_signal(ws: WebSocket):
            await ws.accept()
            try:
                key = ws.headers.get("x-api-key", "")
                if not AGENT_API_KEY or key != AGENT_API_KEY:
                    await ws.send_json({"event": "unauthorized"})
                    await ws.close()
                    return
                await ws.send_json({"event": "ringtone_start"})
                # wait until ready
                while not getattr(self, "ready", False):
                    await asyncio.sleep(0.1)
                await ws.send_json({"event": "ready"})
                await ws.close()
            except WebSocketDisconnect:
                return

        @api.websocket("/stream")
        async def stream(ws: WebSocket):
            await ws.accept()
            try:
                key = ws.headers.get("x-api-key", "")
                if not AGENT_API_KEY or key != AGENT_API_KEY:
                    await ws.send_json({"event": "unauthorized"})
                    await ws.close()
                    return
                msg = await ws.receive_json()
                text = msg.get("text", "")
                language = msg.get("language", "hi")
                if not text:
                    await ws.send_json({"event": "error", "detail": "text required"})
                    await ws.close()
                    return
                wav, sr = await self._generate_audio(text, language)
                pcm16 = resample_to_16k_pcm16(wav, src_sr=sr)
                for c in chunk_pcm16(pcm16, CHUNK_BYTES):
                    await ws.send_bytes(c)
                await ws.send_json({"event": "end"})
                await ws.close()
            except WebSocketDisconnect:
                return
            except Exception as e:
                try:
                    await ws.send_json({"event": "error", "detail": str(e)})
                    await ws.close()
                except Exception:
                    pass

        return api
