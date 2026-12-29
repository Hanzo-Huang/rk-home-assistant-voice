"""SenseVoice Small frontend for HanzoHuang's fixed 20-second graphs."""
import re

import kaldi_native_fbank as kaldi
import numpy as np
import sentencepiece


class SenseVoice:
    name = "sensevoice-small"
    languages = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12}

    def __init__(self, directory, load_graph):
        self.prompts = np.load(directory / "embedding.npy")
        blocks = re.findall(r"\[([^\]]+)\]", (directory / "am.mvn").read_text())
        self.shift, self.scale = [np.fromstring(b, sep=" ", dtype=np.float32)
                                  for b in blocks if len(b.split()) == 560]
        tokenizer, = directory.glob("*.bpe.model")
        self.bpe = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        encoder, = directory.glob("sense-voice-encoder.*.rknn")
        self.encoder = load_graph(encoder)
        self.options = kaldi.FbankOptions()
        self.options.frame_opts.dither = 0
        self.options.frame_opts.window_type = "hamming"
        self.options.mel_opts.num_bins = 80

    def transcribe_audio(self, audio, language):
        if len(audio) < 1600:
            return ""
        bank = kaldi.OnlineFbank(self.options)
        bank.accept_waveform(16000, (audio * 32768).tolist())
        bank.input_finished()
        count = bank.num_frames_ready
        features = np.stack([bank.get_frame(i) for i in range(count)])
        # Stack seven frames every 60 ms, replicating endpoints.
        indices = np.arange(0, count, 6)[:, None] + np.arange(-3, 4)
        stacked = features[indices.clip(0, count - 1)].reshape(-1, 560)
        data = np.zeros((1, 344, 560), dtype=np.float32)
        data[0, :4] = self.prompts[[self.languages[language], 1, 2, 14]]
        end = 4 + len(stacked)
        data[0, 4:end] = (stacked + self.shift) * self.scale
        logits = self.encoder.inference(inputs=[data])[0]
        ids = logits[0, 4:end].argmax(axis=-1)
        # Collapse CTC repeats before removing blank tokens.
        ids = ids[np.r_[True, ids[1:] != ids[:-1]]]
        text = self.bpe.decode(ids[ids != 0].tolist())
        return re.sub(r"<\|.*?\|>", "", text).strip()

    def close(self):
        self.encoder.release()
