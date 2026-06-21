"""Modal app exposing Stable Audio 3 Medium as GPU-backed web endpoints.

Two independent web endpoints (distinct functions/methods):

  POST /text-to-audio    -> generate music/audio from a text prompt
  POST /audio-to-audio   -> transform an uploaded audio clip, guided by a prompt

Model: stabilityai/stable-audio-3-medium  (2B params, 44.1kHz stereo, up to 380s).
Run via the `stable_audio_3` library (StableAudioModel.from_pretrained / .generate).
Flash Attention is required for the Medium model, so the image is built on a CUDA
*devel* base so flash-attn can compile.

Deploy:    modal deploy modal_app.py
Dev/serve: modal serve modal_app.py

The model is gated on Hugging Face. Create a Modal secret named `huggingface`
holding HF_TOKEN (after accepting the license on the model page):
    modal secret create huggingface HF_TOKEN=hf_xxx
"""

import io

import modal

HF_REPO = "stabilityai/stable-audio-3-medium"
MODEL_VARIANT = "medium"          # one of: small-music, small-sfx, medium
HF_CACHE = "/cache/huggingface"   # baked into the image, reused at runtime
SAMPLE_RATE = 44100               # 44.1kHz stereo
MAX_DURATION = 380                # seconds (Medium); Small variants cap at 120
GPU = "A100"                      # fast warm inference; ~6.5GB VRAM needed
CUDA_ARCH = "8.0"                 # must match GPU: A100=8.0, A10G=8.6, L40S=8.9, H100=9.0

# ---------------------------------------------------------------------------
# Image: CUDA devel base (so flash-attn compiles) + torch + stable_audio_3.
# Weights are baked in at build time so cold starts skip the download.
# ---------------------------------------------------------------------------
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.0-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install("torch==2.6.0", "torchaudio==2.6.0", "ninja", "packaging", "wheel")
    # flash-attn must build against the already-installed torch.
    .env({"TORCH_CUDA_ARCH_LIST": CUDA_ARCH, "MAX_JOBS": "4"})
    .run_commands("pip install flash-attn==2.7.4.post1 --no-build-isolation")
    .pip_install(
        "git+https://github.com/Stability-AI/stable-audio-3.git",
        "huggingface_hub>=1.7.1",  # stable-audio-3 requires >=1.7.1
        "fastapi[standard]",
    )
    .env({"HF_HOME": HF_CACHE})
)


def _download_model():
    """Bake the gated weights into the image at build time."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=HF_REPO)


image = image.run_function(
    _download_model, secrets=[modal.Secret.from_name("huggingface-secret")]
)

app = modal.App("stable-audio-3-server", image=image)


# ---------------------------------------------------------------------------
# Model class: weights load once per container (@modal.enter), reused by both
# endpoints. Each endpoint is a distinct method / function.
# ---------------------------------------------------------------------------
@app.cls(
    gpu=GPU,
    min_containers=1,    # keep one warm -> no cold start for the first request
    max_containers=10,   # cap GPU spend; raise to match your workspace GPU quota
    scaledown_window=300,
    timeout=900,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class StableAudio3:
    @modal.enter()
    def load(self):
        import torch
        from stable_audio_3 import StableAudioModel

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = StableAudioModel.from_pretrained(MODEL_VARIANT)
        # Move to GPU if the wrapper exposes a torch-style .to(); harmless no-op
        # if it already manages device placement internally.
        try:
            self.model = self.model.to(self.device)
        except (AttributeError, TypeError):
            pass

    # -- shared core: run generate() and serialize the result to WAV bytes -----
    def _run(self, *, prompt, duration, init_audio=None, init_noise_level=None, extra):
        duration = float(max(1.0, min(float(duration), MAX_DURATION)))

        kwargs = {"prompt": prompt, "duration": duration}
        if init_audio is not None:
            kwargs["init_audio"] = init_audio
            if init_noise_level is not None:
                kwargs["init_noise_level"] = float(init_noise_level)
        # Power-user passthrough (e.g. steps / cfg_scale / sampler / seed) without
        # this server hard-coding params the library version may not accept.
        kwargs.update(extra or {})

        with self.torch.no_grad():
            audio = self.model.generate(**kwargs)
        return self._to_wav_bytes(audio)

    def _to_wav_bytes(self, audio) -> bytes:
        """Normalize whatever generate() returns into 16-bit WAV bytes."""
        import torchaudio

        torch = self.torch
        sr = SAMPLE_RATE

        # generate() may return a tensor, or a (tensor, sr) / (sr, tensor) tuple.
        if isinstance(audio, (tuple, list)):
            a, b = audio[0], audio[1]
            if torch.is_tensor(a):
                tensor, sr = a, int(b)
            else:
                sr, tensor = int(a), b
        else:
            tensor = audio

        tensor = tensor.detach().to(torch.float32).cpu()
        if tensor.dim() == 3:      # (batch, channels, samples) -> drop batch
            tensor = tensor[0]
        if tensor.dim() == 1:      # (samples,) -> (1, samples)
            tensor = tensor.unsqueeze(0)

        peak = torch.max(torch.abs(tensor)).clamp(min=1e-8)
        tensor = (tensor / peak).clamp(-1, 1).mul(32767).to(torch.int16)

        buf = io.BytesIO()
        torchaudio.save(buf, tensor, sr, format="wav")
        return buf.getvalue()

    def _load_init_audio(self, raw: bytes):
        """Decode uploaded bytes. The model expects init_audio as (sample_rate, tensor)."""
        import torchaudio

        tensor, sr = torchaudio.load(io.BytesIO(raw))
        return (sr, tensor)

    # -- ENDPOINT 1: text -> audio --------------------------------------------
    @modal.fastapi_endpoint(method="POST", docs=True)
    def text_to_audio(self, request: dict):
        """JSON: {prompt, duration?, extra?}  ->  audio/wav

        `extra` is an optional dict forwarded to model.generate() for advanced
        params (e.g. steps, cfg_scale, sampler_type, seed).
        """
        from fastapi import Response
        from fastapi.responses import JSONResponse

        request = request or {}
        prompt = request.get("prompt")
        if not prompt:
            return JSONResponse({"error": "missing 'prompt'"}, status_code=400)

        wav = self._run(
            prompt=prompt,
            duration=request.get("duration", 30),
            extra=request.get("extra"),
        )
        return Response(content=wav, media_type="audio/wav")

    # -- ENDPOINT 2: audio -> audio -------------------------------------------
    @modal.fastapi_endpoint(method="POST", docs=True)
    def audio_to_audio(self, request: dict):
        """JSON: {audio_base64, prompt?, duration?, init_noise_level?, extra?} -> audio/wav

        `audio_base64`: base64-encoded source clip (wav/mp3/flac/...).
        `init_noise_level`: how much to transform the input — low keeps it close
        to the source, high diverges toward the prompt.
        """
        import base64

        from fastapi import Response
        from fastapi.responses import JSONResponse

        request = request or {}
        audio_b64 = request.get("audio_base64")
        if not audio_b64:
            return JSONResponse({"error": "missing 'audio_base64'"}, status_code=400)

        try:
            init_audio = self._load_init_audio(base64.b64decode(audio_b64))
        except Exception as e:  # noqa: BLE001
            return JSONResponse(
                {"error": f"could not decode audio: {e}"}, status_code=400
            )

        wav = self._run(
            prompt=request.get("prompt", ""),
            duration=request.get("duration", 30),
            init_audio=init_audio,
            init_noise_level=request.get("init_noise_level", 0.9),
            extra=request.get("extra"),
        )
        return Response(content=wav, media_type="audio/wav")
