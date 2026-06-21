"""Example client for the Stable Audio Modal endpoints.

Usage:
    python client_example.py text   "lofi hip hop beat, mellow, 90 bpm"
    python client_example.py audio  input.wav  "make it a cinematic orchestral version"

Set BASE_URL to the URL printed by `modal deploy` / `modal serve`.
"""

import base64
import sys

import requests

BASE_URL = "https://<your-workspace>--stable-audio-server-stableaudio"


def text_to_audio(prompt: str, out: str = "t2a.wav"):
    r = requests.post(
        f"{BASE_URL}-text-to-audio.modal.run",
        json={"prompt": prompt, "duration": 30},
        timeout=600,
    )
    r.raise_for_status()
    with open(out, "wb") as f:
        f.write(r.content)
    print(f"wrote {out} ({len(r.content)} bytes)")


def audio_to_audio(in_path: str, prompt: str, out: str = "a2a.wav"):
    with open(in_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()
    r = requests.post(
        f"{BASE_URL}-audio-to-audio.modal.run",
        json={
            "audio_base64": audio_b64,
            "prompt": prompt,
            "duration": 30,
            "init_noise_level": 0.9,
        },
        timeout=600,
    )
    r.raise_for_status()
    with open(out, "wb") as f:
        f.write(r.content)
    print(f"wrote {out} ({len(r.content)} bytes)")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "text":
        text_to_audio(sys.argv[2])
    elif mode == "audio":
        audio_to_audio(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("mode must be 'text' or 'audio'")
