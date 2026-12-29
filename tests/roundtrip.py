"""Run inside a speech image with host networking against two Wyoming servers."""
import argparse
import asyncio
import time
import wave

from wyoming.asr import Transcript, Transcribe
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncClient
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize


async def check(port, kind):
    async with AsyncClient.from_uri(f"tcp://127.0.0.1:{port}") as client:
        await client.write_event(Describe().event())
        info = Info.from_event(await client.read_event())
        print(kind, getattr(info, kind)[0].name)


async def run(args):
    await check(args.tts, "tts")
    await check(args.stt, "asr")
    for _ in range(args.repeat):
        chunks = []
        async with AsyncClient.from_uri(f"tcp://127.0.0.1:{args.tts}") as client:
            start = time.monotonic()
            await client.write_event(Synthesize(text=args.text).event())
            while True:
                event = await client.read_event()
                if AudioStop.is_type(event.type):
                    break
                if AudioChunk.is_type(event.type):
                    chunks.append(AudioChunk.from_event(event))
                elif not AudioStart.is_type(event.type):
                    raise RuntimeError(event)
            elapsed = time.monotonic() - start
        pcm = b"".join(c.audio for c in chunks)
        assert any(pcm), "No speech returned"
        fmt = chunks[0]
        if args.wav:
            with wave.open(args.wav, "wb") as output:
                output.setparams((fmt.channels, fmt.width, fmt.rate, 0, "NONE", "NONE"))
                output.writeframes(pcm)
        async with AsyncClient.from_uri(f"tcp://127.0.0.1:{args.stt}") as client:
            await client.write_event(Transcribe(language=args.language).event())
            await client.write_event(AudioStart(rate=fmt.rate, width=fmt.width, channels=fmt.channels).event())
            for chunk in chunks:
                await client.write_event(chunk.event())
            start = time.monotonic()
            await client.write_event(AudioStop().event())
            result = Transcript.from_event(await client.read_event()).text
            print(f"TTS {elapsed:.3f}s STT {time.monotonic()-start:.3f}s {result}")
            assert result.strip() and args.contains.casefold() in result.casefold(), result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts", type=int, default=10200)
    parser.add_argument("--stt", type=int, default=10300)
    parser.add_argument("--language", default="en-US")
    parser.add_argument("--text", default="Turn on the lights in the living room.")
    parser.add_argument("--contains", default="living room")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--wav")
    asyncio.run(asyncio.wait_for(run(parser.parse_args()), 90))
