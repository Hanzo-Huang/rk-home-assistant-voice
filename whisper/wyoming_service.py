#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os
from threading import Lock
from sensevoice import SenseVoice
import time
from functools import partial
from pathlib import Path

import numpy as np
from scipy.signal import resample
from scipy.signal.windows import hann

from rknnlite.api import RKNNLite

from wyoming.server import AsyncServer, AsyncEventHandler
from wyoming.event import Event
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.asr import Transcribe, Transcript
from wyoming.info import Attribution, Describe, Info, AsrProgram, AsrModel

logging.basicConfig(level=logging.INFO)
_LOGGER = logging.getLogger("rknpu-whisper-wyoming")

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_LENGTH = 20
MAX_LENGTH = CHUNK_LENGTH * 100
N_MELS = 80
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "model"
CHUNK_OVERLAP_SEC = 1.0
MIN_CHUNK_RMS = 0.003

END_TOKEN = 50257
SOT_TOKEN = 50258
# Whisper multilingual tokenizer order, starting immediately after SOT.
LANGUAGES = "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su".split()
NO_TIMESTAMPS = 50363
TRANSCRIBE = 50359


class SpeechService:
    def __init__(self, model, language):
        self.model = model
        self.language = language
        self.lock = Lock()
        if language not in model.languages:
            raise ValueError(f"Unsupported {model.name} language: {language}")

    def transcribe_pcm(self, pcm_bytes, rate, width, channels, language):
        audio = pcm_to_float32_mono_16k(pcm_bytes, rate, width, channels)
        if not audio.size:
            return ""
        chunks = split_audio(condition_audio(audio))
        with self.lock:
            return merge_transcripts([text for chunk in chunks
                                      if (text := self.model.transcribe_audio(chunk, language))])


class WhisperRKNN:
    name = "whisper-rknn"
    languages = LANGUAGES

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {self.model_dir}")

        self.encoder_path, self.decoder_path = self._find_models()

        vocab_path = self.model_dir / "vocab_zh.txt"
        mel_filters_path = self.model_dir / "mel_80_filters.txt"
        self.vocab = read_vocab(vocab_path)
        self.mel_filters = np.loadtxt(mel_filters_path, dtype=np.float32).reshape((N_MELS, N_FFT // 2 + 1))

        self.encoder = self._load_rknn(self.encoder_path)
        self.decoder = self._load_rknn(self.decoder_path)

        _LOGGER.info("Loaded encoder: %s", self.encoder_path)
        _LOGGER.info("Loaded decoder: %s", self.decoder_path)

    def _find_models(self):
        files = sorted(self.model_dir.glob("*.rknn"))
        encoder = next((p for p in files if "encoder" in p.name.lower()), None)
        decoder = next((p for p in files if "decoder" in p.name.lower()), None)
        if encoder is None or decoder is None:
            raise FileNotFoundError(f"Need encoder*.rknn and decoder*.rknn in model dir: {self.model_dir}")
        return encoder, decoder

    @staticmethod
    def _load_rknn(path: Path):
        rknn = RKNNLite()
        ret = rknn.load_rknn(str(path))
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {path}, ret={ret}")

        default = "NPU_CORE_0_1_2" if os.getenv("SOC") == "rk3588" else "NPU_CORE_0_1"
        ret = rknn.init_runtime(core_mask=getattr(RKNNLite, os.getenv("NPU_CORES") or default))
        if ret != 0:
            raise RuntimeError(f"init_runtime failed: {path}, ret={ret}")

        return rknn

    def transcribe_audio(self, audio, language):
        # Give short commands onset context without dropping any speech.
        if audio.size > (CHUNK_LENGTH - 1.25) * SAMPLE_RATE:
            return self._decode(audio, language)
        padded = np.pad(audio, (SAMPLE_RATE // 4, SAMPLE_RATE))
        first, retry = (padded, audio) if language in ("en", "fr") else (audio, padded)
        return self._decode(first, language) or self._decode(retry, language)

    def _decode(self, audio, language):
        mel = log_mel_spectrogram(audio, self.mel_filters)
        x_mel = pad_or_trim_mel(mel)[None, ...].astype(np.float32)

        out_encoder = self.encoder.inference(inputs=[x_mel], data_format="nchw")[0]
        text = run_decoder(self.decoder, out_encoder, self.vocab, SOT_TOKEN + 1 + LANGUAGES.index(language))

        return text.strip()

    def close(self):
        self.encoder.release()
        self.decoder.release()


class SpeechEventHandler(AsyncEventHandler):
    def __init__(self, reader, writer, service: SpeechService):
        super().__init__(reader, writer)
        self.service = service
        self.language = service.language
        self.audio = bytearray()
        self.rate = SAMPLE_RATE
        self.width = 2
        self.channels = 1

    async def handle_event(self, event: Event) -> bool:
        if event.type == Describe().event().type:
            await self.write_event(
                Info(
                    asr=[
                        AsrProgram(
                            name=f"rknpu-{self.service.model.name}",
                            description="Rockchip Wyoming STT",
                            version=None,
                            attribution=Attribution(
                                name="Rockchip RKNN",
                                url="https://github.com/airockchip/rknn_model_zoo",
                            ),
                            installed=True,
                            models=[
                                AsrModel(
                                    name=self.service.model.name,
                                    description=self.service.model.name,
                                    version=None,
                                    attribution=Attribution(
                                        name="Rockchip RKNN",
                                        url="https://github.com/airockchip/rknn_model_zoo",
                                    ),
                                    installed=True,
                                    languages=[lang for lang in self.service.model.languages if lang != "auto"],
                                )
                            ],
                        )
                    ]
                ).event()
            )
            return True

        if Transcribe.is_type(event.type):
            requested = Transcribe.from_event(event).language or self.service.language
            lang = requested.lower().replace("_", "-").split("-")[0]
            if lang not in self.service.model.languages:
                _LOGGER.warning("Unsupported language %s, using %s", lang, self.service.language)
                lang = self.service.language
            self.language = lang
            self.audio.clear()
            return True

        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            self.rate = audio_start.rate
            self.width = audio_start.width
            self.channels = audio_start.channels
            self.audio.clear()
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            self.rate = chunk.rate
            self.width = chunk.width
            self.channels = chunk.channels
            self.audio.extend(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            if not self.audio:
                await self.write_event(Transcript(text="").event())
                return True

            audio_seconds = len(self.audio) / max(1, self.rate * self.width * self.channels)
            _LOGGER.info(
                "Transcribing %.2f sec audio: rate=%s width=%s channels=%s",
                audio_seconds,
                self.rate,
                self.width,
                self.channels,
            )

            start_time = time.perf_counter()
            try:
                text = await asyncio.to_thread(
                    self.service.transcribe_pcm,
                    bytes(self.audio),
                    self.rate,
                    self.width,
                    self.channels,
                    self.language,
                )
            except Exception:
                _LOGGER.exception("Transcription failed")
                text = ""

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            realtime_factor = elapsed_ms / max(1.0, audio_seconds * 1000)
            _LOGGER.info(
                "STT latency: %.0f ms for %.2f sec audio, realtime_factor=%.2fx",
                elapsed_ms,
                audio_seconds,
                realtime_factor,
            )
            _LOGGER.info("Transcript: %s", text)
            await self.write_event(Transcript(text=text).event())
            self.audio.clear()
            return True

        return True


def pcm_to_float32_mono_16k(pcm_bytes: bytes, rate: int, width: int, channels: int) -> np.ndarray:
    if rate <= 0:
        raise ValueError(f"Unsupported audio rate: {rate}")
    if channels <= 0:
        raise ValueError(f"Unsupported audio channels: {channels}")
    if not pcm_bytes:
        return np.empty(0, dtype=np.float32)

    usable_bytes = (len(pcm_bytes) // width) * width
    pcm_bytes = pcm_bytes[:usable_bytes]
    if not pcm_bytes:
        return np.empty(0, dtype=np.float32)

    if width == 2:
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(pcm_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif width == 1:
        audio = (np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported audio width: {width}")

    if channels > 1:
        usable = (audio.size // channels) * channels
        audio = audio[:usable]
        if audio.size == 0:
            return np.empty(0, dtype=np.float32)
        audio = audio.reshape(-1, channels).mean(axis=1)

    if rate != SAMPLE_RATE:
        desired_length = int(round(len(audio) / rate * SAMPLE_RATE))
        if desired_length <= 0:
            return np.empty(0, dtype=np.float32)
        audio = resample(audio, desired_length).astype(np.float32)

    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def condition_audio(audio: np.ndarray, target_rms: float = 0.08, max_gain: float = 6.0) -> np.ndarray:
    if audio.size == 0:
        return audio

    audio = audio - float(np.mean(audio))
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))

    if rms > 1e-5 and peak < 0.98:
        gain = min(max_gain, max(1.0, target_rms / rms))
        audio = audio * gain

    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def log_mel_spectrogram(audio: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    pad_mode = "reflect" if audio.size > 1 else "constant"
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2), mode=pad_mode)

    if len(padded) < N_FFT:
        padded = np.pad(padded, (0, N_FFT - len(padded)))

    frame_count = 1 + (len(padded) - N_FFT) // HOP_LENGTH
    window = hann(N_FFT, sym=False).astype(np.float32)

    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
    spectrum = np.fft.rfft(frames[:max(frame_count - 1, 1)] * window)
    magnitudes = np.abs(spectrum).astype(np.float32).T ** 2

    mel_spec = mel_filters @ magnitudes
    log_spec = np.log10(np.clip(mel_spec, 1e-10, None))
    log_spec = np.maximum(log_spec, np.max(log_spec) - 8.0)

    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def pad_or_trim_mel(audio_array: np.ndarray) -> np.ndarray:
    x_mel = np.zeros((N_MELS, MAX_LENGTH), dtype=np.float32)
    real_length = min(audio_array.shape[1], MAX_LENGTH)
    x_mel[:, :real_length] = audio_array[:, :real_length]
    return x_mel


def split_audio(audio: np.ndarray) -> list[np.ndarray]:
    max_samples = CHUNK_LENGTH * SAMPLE_RATE
    overlap = int(CHUNK_OVERLAP_SEC * SAMPLE_RATE)
    step = max_samples - overlap

    if audio.size <= max_samples:
        return [audio] if audio_rms(audio) >= MIN_CHUNK_RMS else []

    chunks = []
    start = 0
    while start < audio.size:
        end = min(start + max_samples, audio.size)
        chunk = audio[start:end]
        if audio_rms(chunk) >= MIN_CHUNK_RMS:
            chunks.append(chunk)

        if end >= audio.size:
            break

        start += step

    return chunks


def audio_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0

    return float(np.sqrt(np.mean(np.square(audio))))


def read_vocab(vocab_path: Path) -> dict[int, bytes]:
    vocab = {}
    for line in vocab_path.read_text().splitlines():
        token, _, encoded = line.partition(" ")
        if int(token) < END_TOKEN:
            vocab[int(token)] = b" " if encoded == "=" else base64.b64decode(encoded + "===")
    return vocab


def run_decoder(
    decoder_model,
    out_encoder: np.ndarray,
    vocab: dict[int, bytes],
    task_code: int,
    max_decode_steps: int = 224,
) -> str:
    tokens = [SOT_TOKEN, task_code, TRANSCRIBE, NO_TIMESTAMPS]
    context_length = 12
    output = bytearray()
    pop_id = context_length

    tokens = tokens * int(context_length / 4)

    for _ in range(max_decode_steps):
        out_decoder = decoder_model.inference(
            inputs=[
                np.asarray([tokens], dtype=np.int64),
                out_encoder,
            ],
            data_format="nchw",
        )[0]

        next_token = select_next_token(out_decoder[0, -1])

        if next_token == END_TOKEN:
            break

        tokens.append(next_token)

        if pop_id > 4:
            pop_id -= 1

        tokens.pop(pop_id)
        output.extend(vocab[next_token])
    else:
        _LOGGER.warning("Decoder stopped after max_decode_steps=%s without end token", max_decode_steps)

    return output.decode("utf-8", errors="replace").strip()


def select_next_token(logits: np.ndarray) -> int:
    return int(np.argmax(logits[:END_TOKEN + 1]))


def merge_transcripts(transcripts: list[str]) -> str:
    merged = ""
    for transcript in transcripts:
        transcript = transcript.strip()
        if not transcript:
            continue

        if not merged:
            merged = transcript
            continue

        merged = merge_two_transcripts(merged, transcript)

    return merged.strip()


def merge_two_transcripts(left: str, right: str, max_overlap_chars: int = 80) -> str:
    normalized_left = left.lower()
    normalized_right = right.lower()
    max_overlap = min(len(left), len(right), max_overlap_chars)

    for overlap in range(max_overlap, 0, -1):
        if normalized_left[-overlap:] == normalized_right[:overlap]:
            return left + right[overlap:]

    separator = "" if left.endswith((" ", "\n")) or right.startswith((" ", "\n")) else " "
    return left + separator + right


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default="tcp://0.0.0.0:10300")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--language", default=os.getenv("STT_LANGUAGE", "en"))
    args = parser.parse_args()

    directory = Path(args.model_dir)
    if (directory / "embedding.npy").exists():
        model = SenseVoice(directory, WhisperRKNN._load_rknn)
    else:
        model = WhisperRKNN(directory)
    service = SpeechService(model, args.language)
    server = AsyncServer.from_uri(args.uri)

    _LOGGER.info("Starting Wyoming %s server on %s", model.name, args.uri)

    try:
        await server.run(partial(SpeechEventHandler, service=service))
    finally:
        model.close()


if __name__ == "__main__":
    asyncio.run(main())
