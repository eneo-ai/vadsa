"""Smoke test for a running vadsa: one clip of speech through /v1/realtime.

Exits 0 when at least one transcription.delta and a transcription.done arrive, 1 otherwise.
Run it against the built image on a GPU host before a release; CI has no GPU, and the
tests use the fake engine, so nothing else decodes on CUDA inside the image.

    VADSA_KEY=... uv run python scripts/realtime_smoke.py speech.wav [ws://host:8000/v1/realtime]

Needs ffmpeg, and the `websockets` package that `uvicorn[standard]` installs.
"""

import asyncio
import base64
import json
import os
import subprocess
import sys

import websockets

MODEL = os.environ.get("VADSA_MODEL", "KlangAI/pianissimo-sv")
CHUNK = 3200  # 100 ms of 16 kHz PCM16


async def main(pcm: bytes, url: str) -> int:
    headers = {"Authorization": f"Bearer {os.environ['VADSA_KEY']}"}
    deltas = 0
    done = False
    async with websockets.connect(url, additional_headers=headers) as ws:
        await ws.send(json.dumps({"type": "session.update", "model": MODEL}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        async def send_audio() -> None:
            # at speaking pace, as a microphone would: faster ends as falling_behind
            for start in range(0, len(pcm), CHUNK):
                audio = base64.b64encode(pcm[start : start + CHUNK]).decode()
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio}))
                await asyncio.sleep(0.1)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))

        sender = asyncio.create_task(send_audio())
        try:
            async for message in ws:
                event = json.loads(message)
                if event["type"] == "transcription.delta":
                    deltas += 1
                    print(event["delta"], end="", flush=True)
                elif event["type"] == "transcription.done":
                    done = True
                    print()
                elif event["type"] == "error":
                    print(f"\n{event['code']}: {event['error']}", file=sys.stderr)
        finally:
            sender.cancel()
    if deltas and done:
        print(f"ok: {deltas} deltas", file=sys.stderr)
        return 0
    print(f"failed: {deltas} deltas, done={done}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    target = sys.argv[2] if len(sys.argv) > 2 else "ws://127.0.0.1:8000/v1/realtime"
    decoded = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            sys.argv[1],
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    sys.exit(asyncio.run(main(decoded, target)))
