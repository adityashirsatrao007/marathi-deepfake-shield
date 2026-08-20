"""Real-time streaming demo client for the Marathi Deepfake Shield API.

Opens a websocket to /stream and feeds raw PCM16 (16kHz, mono) audio from a
local wav file in 0.1s frames. The server scores every 3s sliding window and
returns the running verdict.

Usage:
    python -m demo.stream_client --file data/corpus/fake_mms/fake_mms_003.wav
    python -m demo.stream_client --file data/eval/sample/real/real_1.wav --url ws://localhost:8000/stream
"""
from __future__ import annotations

import argparse
import asyncio
import io
import math

import numpy as np
import soundfile as sf


async def main(args) -> None:
    data, sr = sf.read(args.file, dtype="float32")
    if sr != 16_000 and math.gcd(sr, 16_000):
        from src.audio_utils import _resample
        data = _resample(data, sr, 16_000)
    data = np.asarray(data, dtype=np.float32)
    pcm = (data * 32767).astype(np.int16).tobytes()

    try:
        import websockets
    except ImportError:
        print("pip install websockets")
        return

    frame = max(1, 1600)  # 0.1s
    print(f"streaming {len(data)/16000:.1f}s from {args.file}")
    async with websockets.connect(args.url) as ws:
        for i in range(0, len(pcm), frame):
            await ws.send(pcm[i : i + frame])
            try:
                resp = await asyncio.wait_for(ws.recv(), timeout=1.0)
                print("server:", resp)
            except asyncio.TimeoutError:
                pass
            await asyncio.sleep(0.03)
        await ws.close()
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/eval/sample/fake/fake_0.wav")
    ap.add_argument("--url", default="ws://localhost:8000/stream")
    args = ap.parse_args()
    asyncio.run(main(args))