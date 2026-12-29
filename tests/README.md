# Hardware checks

Run on an ARM64 board with the three Wyoming services active. These commands use the Python 3.11 environment in the TTS image. Run them from the repository root.

```bash
client() {
  docker run --rm --network host -v "$PWD/tests:/tests" -w /tests \
    "$(docker compose config --images piper)" python "$@"
}

# English defaults
client roundtrip.py
# For a French voice with Whisper
client roundtrip.py --language fr-FR --text "Allume la lumière dans la cuisine." --contains cuisine
# For a Spanish voice with Whisper
client roundtrip.py --language es-ES --text "Enciende la luz de la cocina." --contains cocina
# For Mandarin with either recognizer
client roundtrip.py --language zh-CN --text "请打开客厅的灯。" --contains 客
```

The client checks Wyoming discovery, non-silent PCM, and a transcript substring. It reports wall time from synthesis request to audio stop, then from STT audio stop to transcript. The second request reuses the same text. Restart TTS before timing an uncached request. Add `--wav /tests/sample.wav` to save a clip.

For wake detection put a positive and unrelated negative 16-bit mono WAV in tests/ and run `client wake.py positive.wav negative.wav okay_nabu 10400`. Repeat with `hey_jarvis` and a matching positive. Try recordings from the actual microphone at different distances and background levels before adjusting the threshold.

## reComputer devkit results

Both RK3576 and RK3588 ran ARM64 images built on seeed-ubuntu. The input was synthesized speech, sent through loopback TCP. Results below are individual observations in milliseconds, including Wyoming transport, with models already loaded. They exclude the conversation agent and microphone.

| Check | RK3576 | RK3588 |
| --- | ---: | ---: |
| Amy, first English request | 265 | 240 |
| Amy, same request cached | 16 | 5 |
| Whisper, English first request | 769 | 1011 |
| SenseVoice, English second request | 620 | 1035 |
| MMS Spanish, first request | 782 | 624 |
| MMS French, first request | 723 | 595 |

Whisper returned the expected English, Spanish, French and Mandarin commands on both boards. SenseVoice returned the English and Mandarin commands. The RK3576 also passed with Alan, Davefx and Siwis. The wake service detected both positive phrases on both boards and rejected “Turn on the lights in the living room” for both models with trigger level 2. These checks do not estimate error rates, recognition accuracy across all prompts, or performance under concurrent load.
