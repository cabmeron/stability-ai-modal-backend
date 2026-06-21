# Stable Audio 3 on Modal — GPU music-generation endpoints

GPU-backed web endpoints for music/audio generation using
[`stabilityai/stable-audio-3-medium`](https://huggingface.co/stabilityai/stable-audio-3-medium)
(2B params, 44.1 kHz stereo, up to 380s) running on Modal via the
[`stable_audio_3`](https://github.com/Stability-AI/stable-audio-3) library.

## Endpoints

| Function          | Method | Body (JSON)                                                  |
|-------------------|--------|--------------------------------------------------------------|
| `text_to_audio`   | POST   | `prompt`, `duration?`, `extra?`                              |
| `audio_to_audio`  | POST   | `audio_base64`, `prompt?`, `duration?`, `init_noise_level?`, `extra?` |

Both return raw `audio/wav` bytes. `extra` is an optional dict forwarded to
`model.generate()` for advanced params (e.g. `steps`, `cfg_scale`, `sampler_type`,
`seed`) without the server hard-coding them.

## Setup

```bash
pip install modal
modal token new                      # one-time auth

# Accept the license at the HF model page above, then:
modal secret create huggingface HF_TOKEN=hf_xxx
```

## Run

```bash
modal serve modal_app.py     # ephemeral, hot-reloading dev URLs
modal deploy modal_app.py    # persistent deployment
```

> First build is slow: it compiles **Flash Attention** (required for the Medium
> model) on a CUDA devel base and bakes the gated weights into the image.

Modal prints the two endpoint URLs, e.g.
`https://<workspace>--stable-audio-3-server-stableaudio3-text-to-audio.modal.run`.

## Call

```bash
# text -> audio
curl -X POST <text-to-audio-url> \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"house music, festival energy, euphoric build, 124 bpm","duration":30}' \
  -o out.wav

# audio -> audio
B64=$(base64 -i input.wav)
curl -X POST <audio-to-audio-url> \
  -H 'Content-Type: application/json' \
  -d "{\"audio_base64\":\"$B64\",\"prompt\":\"bossa nova bassline\",\"init_noise_level\":0.9}" \
  -o out.wav
```

Or use `client_example.py` (set `BASE_URL` first).

## Measured performance (A100, deployed)

| Request                  | Time   |
|--------------------------|--------|
| Cold start (first call)  | ~19–60s (model load into VRAM) |
| Warm text→audio, 10s     | ~1.2s  |
| Warm text→audio, 30s     | ~1.6s  |
| Warm audio→audio, 10s    | ~2.2s  |

`min_containers=1` keeps one container warm so normal traffic skips the cold start.
Parallel requests autoscale to more containers, up to `max_containers`.

## Notes (verified)

- `init_audio` must be passed as `(sample_rate, tensor)` — the order the library
  expects (note: that's the *reverse* of `torchaudio.load()`'s `(tensor, sr)`).
- `model.generate()` returns a tensor; `_to_wav_bytes` also tolerates a
  `(tensor, sr)` / `(sr, tensor)` tuple.
- `from_pretrained("medium")` resolves to the gated HF repo via `HF_TOKEN`; the
  `huggingface-secret` is attached at both build and runtime.
- `duration` is clamped to 1–380s (Medium limit).
- `stable-audio-3` requires `huggingface_hub>=1.7.1`.
- GPU defaults to `A100` (`CUDA_ARCH=8.0`). Flash Attention is required for Medium
  and is compiled at build time — change `CUDA_ARCH` + `GPU` together if you switch
  GPUs (A100=8.0, A10G=8.6, L40S=8.9, H100=9.0).
- To use a smaller/faster variant, set `MODEL_VARIANT` (`small-music` / `small-sfx`)
  and `HF_REPO` accordingly; Small variants cap at 120s.
