"""Stream a local audio file to /stream at real-time pace and print each verdict.

    python -m demo.stream_client --file data/eval/sample/fake/mms_marathi.wav
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os

import numpy as np
import websockets

from src.audio_utils import TARGET_SR, load_audio

FRAME = TARGET_SR // 10  # 0.1 s


async def stream(path: str, url: str) -> None:
    pcm = (np.clip(load_audio(path), -1, 1) * 32767).astype("<i2")
    token = os.environ.get("MDS_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    print(f"streaming {len(pcm) / TARGET_SR:.1f}s from {path}")

    async with websockets.connect(url, additional_headers=headers) as ws:
        async def show() -> None:
            async for message in ws:
                reply = json.loads(message)
                if reply.get("verdict") != "BUFFERING":
                    print(reply)

        printer = asyncio.create_task(show())
        for i in range(0, len(pcm), FRAME):
            await ws.send(pcm[i:i + FRAME].tobytes())
            await asyncio.sleep(0.1)
        await asyncio.sleep(1.5)  # let the last window finish scoring
        await ws.close()
        await printer


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="data/eval/sample/fake/mms_marathi.wav")
    ap.add_argument("--url", default="ws://localhost:8000/stream")
    args = ap.parse_args()
    asyncio.run(stream(args.file, args.url))
