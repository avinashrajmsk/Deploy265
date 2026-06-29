"""
Svara TTS deployment on Modal.com (L4 GPU).
Model: kenpath/svara-tts-v1 (Orpheus-style Llama -> SNAC discrete audio tokens)
"""
import asyncio
import os
import re
import time
import modal

app = modal.App("svara-tts-service")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "torch==2.4.1",
        "torchaudio==2.4.1",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "fastapi==0.115.0",
        "uvicorn[standard]==0.30.6",
        "websockets==13.1",
        "soundfile==0.12.1",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "huggingface_hub==0.26.2",
        "accelerate==1.1.1",
        "safetensors==0.4.5",
        "sentencepiece==0.2.0",
        "protobuf==5.28.2",
        "snac==1.2.1",
    )
    .add_local_python_source("audio_utils")
)

model_cache = modal.Volume.from_name("svara-model-cache", create_if_missing=True)

SVARA_MODEL_ID = "kenpath/svara-tts-v1"
SNAC_MODEL_ID = "hubertsiuzdak/snac_24khz"
SVARA_DIR = "/models/svara-tts-v1"
SNAC_DIR = "/models/snac_24khz"

SR = 24_000

LANG_MAP = {
    "hi": "Hindi", "hindi": "Hindi",
    "hinglish": "Hindi",  # Svara expects Hindi label; code-mixed text works inside
    "en": "English", "english": "English",
    "bn": "Bengali", "bengali": "Bengali",
    "mr": "Marathi", "marathi": "Marathi",
    "te": "Telugu", "telugu": "Telugu",
    "kn": "Kannada", "kannada": "Kannada",
    "ta": "Tamil", "tamil": "Tamil",
    "ml": "Malayalam", "malayalam": "Malayalam",
    "gu": "Gujarati", "gujarati": "Gujarati",
    "pa": "Punjabi", "punjabi": "Punjabi",
    "ne": "Nepali", "nepali": "Nepali",
    "sa": "Sanskrit", "sanskrit": "Sanskrit",
    "as": "Assamese", "assamese": "Assamese",
    "bho": "Bhojpuri", "bhojpuri": "Bhojpuri",
    "mag": "Magahi", "magahi": "Magahi",
    "hne": "Chhattisgarhi", "chhattisgarhi": "Chhattisgarhi",
    "mai": "Maithili", "maithili": "Maithili",
    "brx": "Bodo", "bodo": "Bodo",
    "doi": "Dogri", "dogri": "Dogri",
}

STYLE_RE = re.compile(r"<(neutral|formal|chat|clear|happy|surprise|sad|fear|anger|disgust)>")


def _ensure_models_downloaded():
    """Download model weights to the shared volume once. Runs on CPU during the
    snapshot phase so the (slow) network download is never on the hot path."""
    from huggingface_hub import snapshot_download

    hf_token = os.environ.get("HF_TOKEN")

    os.makedirs(SVARA_DIR, exist_ok=True)
    if not os.path.exists(os.path.join(SVARA_DIR, "config.json")):
        print(f"[download] fetching {SVARA_MODEL_ID} ...")
        snapshot_download(
            repo_id=SVARA_MODEL_ID,
            local_dir=SVARA_DIR,
            token=hf_token,
            allow_patterns=[
                "config.json",
                "chat_template.jinja",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "*.safetensors",
                "model.safetensors.index.json",
            ],
        )
    os.makedirs(SNAC_DIR, exist_ok=True)
    if not os.path.exists(os.path.join(SNAC_DIR, "config.json")):
        print(f"[download] fetching {SNAC_MODEL_ID} ...")
        snapshot_download(repo_id=SNAC_MODEL_ID, local_dir=SNAC_DIR, token=hf_token)
    try:
        model_cache.commit()
    except Exception:
        pass


@app.cls(
    gpu="L4",
    image=image,
    secrets=[
        modal.Secret.from_name("agent_api_key"),
        modal.Secret.from_name("hf_token"),
    ],
    volumes={"/models": model_cache},
    # Keep ONE container always warm so production calls have ~zero cold start.
    # Cold start only happens on (re)deploy or if a second concurrent burst
    # needs to scale out.
    min_containers=1,
    # Keep idle containers alive for 5 min before scaling down -> bursts of
    # traffic reuse a warm container instead of paying the load cost each time.
    scaledown_window=300,
    timeout=600,
    # Memory snapshots: Modal snapshots the process after the CPU-only init
    # (weights loaded into CPU RAM) so future cold starts restore from the
    # snapshot instead of re-running it. Big win on load time.
    enable_memory_snapshot=True,
)
@modal.concurrent(max_inputs=4)
class SvaraTTS:
    @modal.enter(snap=True)
    def load_cpu(self):
        """CPU-only phase — captured in the memory snapshot.

        We download weights and build the model on CPU here. This is the
        expensive, deterministic part; snapshotting it means later cold starts
        skip the download + CPU construction entirely.
        """
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from snac import SNAC

        self.ready = False
        self.lock = asyncio.Lock()
        t0 = time.time()

        _ensure_models_downloaded()

        # bf16 is fine to materialise on CPU; we move to GPU in the gpu phase.
        self.dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(SVARA_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(
            SVARA_DIR, torch_dtype=self.dtype
        )
        self.model.eval()

        self.snac = SNAC.from_pretrained(SNAC_MODEL_ID, cache_dir=SNAC_DIR)
        self.snac.eval()

        self.device = "cpu"
        print(f"[load_cpu] snapshot-ready in {int((time.time() - t0) * 1000)} ms")

    @modal.enter(snap=False)
    def load_gpu(self):
        """GPU phase — runs after snapshot restore on every container start.

        Only moves the already-built models onto the GPU + one warm inference.
        This is the only work paid on a cold start now.
        """
        import torch

        t0 = time.time()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_bf16_supported():
            # fall back to fp16 on GPUs without bf16
            self.dtype = torch.float16
            self.model = self.model.to(self.dtype)
            self.snac = self.snac.to(self.dtype)

        self.model = self.model.to(self.device)
        self.snac = self.snac.to(self.device)
        print(f"[load_gpu] device={self.device} dtype={self.dtype}")

        # Warm the CUDA kernels / compile graphs with a tiny inference so the
        # FIRST real request is fast too.
        try:
            self._generate_audio_sync("नमस्ते", "hi", "Female", max_new_tokens=64)
            print("[load_gpu] warm inference ok")
        except Exception as e:
            print(f"[load_gpu] warm inference warning: {e}")

        self.ready = True
        self._load_ms = int((time.time() - t0) * 1000)
        print(f"[load_gpu] ready in {self._load_ms} ms")

    def _process_prompt(self, language: str, gender: str, text: str):
        import torch
        lang_label = LANG_MAP.get((language or "hi").lower(), "Hindi")
        style_match = STYLE_RE.search(text)
        style_tag = f"<{style_match.group(1)}>" if style_match else ""
        text_clean = STYLE_RE.sub("", text).strip()
        tail = f" {style_tag}" if style_tag and style_tag != "<neutral>" else ""
        prompt = f"{lang_label} ({gender}): {text_clean}{tail}"

        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        start_token = torch.tensor([[128259]], dtype=torch.int64)
        end_tokens = torch.tensor([[128009, 128260]], dtype=torch.int64)
        ids = torch.cat([start_token, input_ids, end_tokens], dim=1).to(self.device)
        am = torch.ones_like(ids).to(self.device)
        return ids, am

    @staticmethod
    def _parse_output(generated_ids):
        token_to_find = 128257
        token_to_remove = 128258
        idx = (generated_ids == token_to_find).nonzero(as_tuple=True)
        if len(idx[1]) > 0:
            cropped = generated_ids[:, idx[1][-1] + 1:]
        else:
            cropped = generated_ids
        processed = [row[row != token_to_remove] for row in cropped]
        row = processed[0]
        trimmed = row[: (row.size(0) // 7) * 7]
        return [int(t.item()) - 128266 for t in trimmed]

    def _redistribute_codes(self, code_list):
        import torch
        layer_1, layer_2, layer_3 = [], [], []
        for i in range((len(code_list) + 1) // 7):
            base = 7 * i
            if base + 6 >= len(code_list):
                break
            layer_1.append(code_list[base + 0])
            layer_2.append(code_list[base + 1] - 4096)
            layer_3.append(code_list[base + 2] - (2 * 4096))
            layer_3.append(code_list[base + 3] - (3 * 4096))
            layer_2.append(code_list[base + 4] - (4 * 4096))
            layer_3.append(code_list[base + 5] - (5 * 4096))
            layer_3.append(code_list[base + 6] - (6 * 4096))
        codes = [torch.tensor(x, device=self.device).unsqueeze(0) for x in [layer_1, layer_2, layer_3]]
        with torch.inference_mode():
            audio = self.snac.decode(codes).detach().squeeze().cpu().float().numpy()
        return audio

    def _generate_audio_sync(self, text: str, language: str = "hi", gender: str = "Female",
                              temperature: float = 0.6, top_p: float = 0.95,
                              repetition_penalty: float = 1.1, max_new_tokens: int = 2000):
        import torch
        import numpy as np
        input_ids, attention_mask = self._process_prompt(language, gender, text)
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                num_return_sequences=1,
                eos_token_id=128258,
            )
        code_list = self._parse_output(generated)
        if not code_list:
            return np.zeros(SR // 4, dtype=np.float32), SR
        audio = self._redistribute_codes(code_list)
        return audio.astype("float32"), SR

    async def _generate_audio(self, text: str, language: str = "hi", gender: str = "Female"):
        async with self.lock:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, self._generate_audio_sync, text, language, gender
            )

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
        from fastapi.responses import Response, JSONResponse
        from fastapi.middleware.cors import CORSMiddleware
        from audio_utils import resample_to_16k_pcm16, pcm16_to_wav_bytes, chunk_pcm16, CHUNK_BYTES

        api = FastAPI(title="Svara TTS")

        # CORS: browser sends an OPTIONS preflight before any POST that carries a
        # custom header (X-API-Key). Without this middleware FastAPI answers the
        # preflight with 405 Method Not Allowed and the request never reaches POST.
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],          # demo is public; tighten to your domains in prod
            allow_credentials=False,
            allow_methods=["*"],          # includes OPTIONS, POST, GET
            allow_headers=["*"],          # includes X-API-Key, Content-Type
            expose_headers=["*"],
            max_age=86400,                # cache preflight for 24h -> fewer OPTIONS calls
        )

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
            try:
                await self._generate_audio("नमस्ते", "hi", "Female")
            except Exception as e:
                return JSONResponse({"ready": False, "error": str(e)}, status_code=500)
            return {"ready": True, "ms": int((time.time() - t0) * 1000)}

        @api.post("/synthesize")
        async def synthesize(req: Request, x_api_key: str = Header(default="", alias="X-API-Key")):
            _check_auth(x_api_key)
            body = await req.json()
            text = (body or {}).get("text", "")
            language = (body or {}).get("language", "hi")
            gender = (body or {}).get("gender", "Female")
            if not text:
                raise HTTPException(status_code=400, detail="text required")
            wav, sr = await self._generate_audio(text, language, gender)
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
                gender = msg.get("gender", "Female")
                if not text:
                    await ws.send_json({"event": "error", "detail": "text required"})
                    await ws.close()
                    return
                wav, sr = await self._generate_audio(text, language, gender)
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
