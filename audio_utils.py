"""Audio utilities: resample 24kHz -> 16kHz mono 16-bit PCM for telephony."""
import io
import numpy as np
import torch
import torchaudio
from scipy.signal import resample_poly

SRC_SR = 24000
DST_SR = 16000
CHUNK_MS = 40
CHUNK_BYTES = int(DST_SR * (CHUNK_MS / 1000.0)) * 2  # 1280 bytes (640 samples * 2 bytes)
CHUNK_SAMPLES = CHUNK_BYTES // 2  # 640 samples


def _to_mono_np(audio) -> np.ndarray:
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio)
    if audio.ndim > 1:
        # average channels
        if audio.shape[0] < audio.shape[-1]:
            audio = audio.mean(axis=0)
        else:
            audio = audio.mean(axis=-1)
    return audio.astype(np.float32).reshape(-1)


def resample_to_16k_pcm16(audio, src_sr: int = SRC_SR) -> bytes:
    """Resample arbitrary float audio to 16kHz mono int16 PCM bytes."""
    arr = _to_mono_np(audio)
    if src_sr != DST_SR:
        # use resample_poly for speed
        from math import gcd
        g = gcd(src_sr, DST_SR)
        up = DST_SR // g
        down = src_sr // g
        arr = resample_poly(arr, up, down).astype(np.float32)
    # clip and convert
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    return pcm16.tobytes()


def pcm16_to_wav_bytes(pcm16_bytes: bytes, sample_rate: int = DST_SR) -> bytes:
    """Wrap raw PCM16 mono bytes into a WAV container."""
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


def chunk_pcm16(pcm16_bytes: bytes, chunk_bytes: int = CHUNK_BYTES):
    """Yield fixed-size PCM16 chunks. Last chunk is zero-padded to full size."""
    total = len(pcm16_bytes)
    for i in range(0, total, chunk_bytes):
        c = pcm16_bytes[i:i + chunk_bytes]
        if len(c) < chunk_bytes:
            c = c + b"\x00" * (chunk_bytes - len(c))
        yield c
