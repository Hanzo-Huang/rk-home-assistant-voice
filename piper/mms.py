"""MMS hybrid-v1 ONNX duration encoder and RKNN waveform decoder."""
import json
import unicodedata
from types import SimpleNamespace

import numpy as np


class MmsVoice:
    def __init__(self, directory, session, decoder):
        self.session = session
        self.decoder = decoder
        self.vocab = json.loads((directory / "vocab.json").read_text())
        self.meta = json.loads((directory / "runtime.json").read_text())
        self.config = SimpleNamespace(sample_rate=self.meta["sample_rate"], speaker_id_map={})
        self.frames = np.arange(self.meta["frame_count"])
        self.noise = np.random.default_rng(42).standard_normal(
            (1, 192, len(self.frames)), dtype=np.float32)

    def close(self):
        self.decoder.release()

    def pcm(self, text, config):
        text = unicodedata.normalize("NFC", " ".join(text.lower().split()))
        if any(c.isalnum() and c not in self.vocab for c in text):
            raise ValueError("Unsupported character for this MMS voice")
        tokens = [self.vocab[c] for c in text if c in self.vocab]
        if not tokens:
            return b""
        size = len(tokens) * 2 + 1
        if size > self.meta["token_count"]:
            return self._split(text, config)
        ids = np.zeros((1, self.meta["token_count"]), dtype=np.int64)
        ids[0, 1:size:2] = tokens
        mask = np.zeros_like(ids)
        mask[:, :size] = 1
        duration, valid, mean, logvar = self.session.run(
            None, {"input_ids": ids, "attention_mask": mask})
        lengths = np.ceil(np.exp(duration) * valid * (config.length_scale or 1.0))
        ends = np.cumsum(lengths)
        if not np.isfinite(ends).all() or ends[-1] < 1:
            raise ValueError("Invalid MMS duration")
        if ends[-1] > len(self.frames):
            return self._split(text, config)
        # Each valid decoder frame attends to exactly one input token.
        alignment = np.zeros((1, 1, len(self.frames), ids.size), dtype=np.float32)
        frames = self.frames[:int(ends[-1])]
        alignment[0, 0, frames, np.searchsorted(ends, frames, side="right")] = 1
        output_mask = (self.frames < ends[-1])[None, None].astype(np.float32)
        audio = self.decoder.inference(
            inputs=[alignment, output_mask, mean, logvar, self.noise], data_format="nchw"
        )[0].ravel()[:len(frames) * self.meta["hop_length"]]
        if not np.isfinite(audio).all() or not audio.size:
            raise RuntimeError("Invalid MMS audio")
        return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()

    def _split(self, text, config):
        if len(text) < 2:
            raise ValueError("MMS duration exceeds model capacity")
        midpoint = len(text) // 2
        cut = min((i for i, c in enumerate(text) if c == " "),
                  key=lambda i: abs(i - midpoint), default=midpoint)
        return self.pcm(text[:cut], config) + self.pcm(text[cut:], config)
