# Home Assistant Voice on RK3576 and RK3588

Run Home Assistant Assist locally using Wyoming speech recognition, synthesis and wake-word detection. Whisper Base and SenseVoice Small use the Rockchip NPU. Piper and MMS use a CPU ONNX encoder and an NPU decoder. The stack also includes a Qwen2.5 1.5B RKLLM server on port 8001.

## Start the stack

Use Linux ARM64 with the Rockchip NPU driver, Docker Engine and Compose. The speech and LLM containers use privileged device access. Keep the unauthenticated ports on a trusted network.

```bash
git clone https://github.com/Hanzo-Huang/rk3576-home-assistant-voice.git
cd rk3576-home-assistant-voice
# Choose one preset
cp .env.example .env   # RK3576
# cp rk3588.env .env   # RK3588, including the W8A8 LLM tag

docker compose up -d --build
docker compose ps
docker compose logs -f whisper piper openwakeword
```

Use `docker compose --profile homeassistant up -d --build` to include Home Assistant on port 8123. To use just speech and wake detection, run `docker compose up -d --build whisper piper openwakeword`. Stop with `docker compose --profile homeassistant down`.

Builds download the selected board's model files from pinned Hugging Face revisions. You can build the ARM64 images on another machine with Buildx and ARM64 emulation. Copy the same Compose files and .env to the board. For example, run the following from the build host with SSH access to the board.

```bash
docker compose build whisper piper
docker save --platform linux/arm64 $(docker compose config --images whisper piper) | gzip -1 | ssh "$BOARD" 'gzip -d | docker load'
# On the board, from the project directory
docker compose up -d --no-build
```

Once the matching images have been published to GHCR, `docker compose pull` can replace the build and transfer steps for Whisper, SenseVoice and Piper. MMS is build-only. Never mix RK3576 and RK3588 graphs.

## Choose a language and voice

Set these variables in .env alongside the board preset. Rebuild after changing the board, model or voice. Each container serves one installed model.

| Setting | Choices |
| --- | --- |
| STT_MODEL | `whisper` (default) or `sensevoice` |
| STT_LANGUAGE | `en` (default), `zh`, `es`, `fr` or another supported language code |
| PIPER_VOICE on either board | `en_US-amy-medium` (default), `zh_CN-huayan-medium`, `es_ES-mms`, `fr_FR-mms` |
| Additional RK3576 voices | `en_GB-alan-medium`, `es_ES-davefx-medium`, `fr_FR-siwis-medium` |

Whisper accepts the multilingual tokenizer's 99 language prompts. Accuracy varies by language. SenseVoice supports English, Mandarin, Cantonese (`yue`), Japanese and Korean, plus `auto` for language detection. Wyoming requests such as `fr-FR` override the configured default for that utterance. Missing or unsupported requests use the configured default. Both recognizers split long recordings into overlapping 20-second windows.

For Spanish on either board, set these values and run `docker compose up -d --build whisper piper`.

```dotenv
STT_MODEL=whisper
STT_LANGUAGE=es
PIPER_VOICE=es_ES-mms
```

For Mandarin, try `STT_MODEL=sensevoice`, `STT_LANGUAGE=zh` and `PIPER_VOICE=zh_CN-huayan-medium`. Match the Assist pipeline language to the selected voice.

The TTS service caches up to 16 short responses in memory, keyed by text, speaker and synthesis settings. Set `TTS_CACHE_SIZE=0` to disable caching. STT uses both RK3576 cores or all three RK3588 cores by default. To share the NPU with other applications, try `NPU_CORES=NPU_CORE_AUTO`.

### Model sources

[Whisper](https://huggingface.co/HanzoHuang/Whisper-RKNN2), [SenseVoice Small](https://huggingface.co/HanzoHuang/SenseVoice-RKNN2), [Piper](https://huggingface.co/HanzoHuang/Piper-RKNN2) and [MMS](https://huggingface.co/HanzoHuang/MMS-TTS-RKNN2) come from HanzoHuang's RKNN2 repositories. The MMS model cards specify CC BY-NC 4.0 for noncommercial use. Review each Piper voice card and the FunASR license for SenseVoice. See [the downloader](runtime/download_model.py) for revisions and [the voice catalog](piper/models.json) for board coverage.

## Wake words

Choose the wake word in Home Assistant. The pinned openWakeWord image includes `okay_nabu`, `hey_jarvis`, `alexa`, `hey_mycroft` and `hey_rhasspy`. Place compatible custom .tflite models in `wake-models/` and restart openwakeword to discover them. The old preload option is deprecated.

The defaults require two activations at a threshold of 0.5 and use a two-second cooldown. If the assistant misses quiet speech, test `WAKE_TRIGGER_LEVEL=1`. For unwanted activations, increase `WAKE_THRESHOLD` gradually. Set `WAKE_REFRACTORY_SECONDS` for the cooldown. Recreate the service with `docker compose up -d openwakeword` after editing .env.

## Configure Home Assistant

### 1. Add the Wyoming services

In Home Assistant:

1. Open **Settings -> Devices & services**.
2. Select **Add integration**.
3. Search for **Wyoming Protocol**.
4. Add each service below, using the board IP address as the host.

| Service | Host | Port |
| --- | --- | ---: |
| Whisper or SenseVoice STT | board IP | `10300` |
| Piper or MMS TTS | board IP | `10200` |
| openWakeWord | board IP | `10400` |

### 2. Create an Assist pipeline

In Home Assistant:

1. Open **Settings -> Voice assistants**.
2. Create a new Assist pipeline, or edit an existing one.
3. Select the Wyoming speech recognition service for speech-to-text.
4. Select the Wyoming speech synthesis service for text-to-speech.
5. Select the Wyoming openWakeWord service for wake-word detection.

At this point, Home Assistant can use the local speech services.

### 3. Install HACS if needed

If HACS is already installed in Home Assistant, skip this step.

If you are running Home Assistant from this compose stack, install HACS inside the Home Assistant container:

```bash
sudo docker compose exec homeassistant bash -c "wget -O - https://get.hacs.xyz | bash -"
sudo docker compose restart homeassistant
```

For other Home Assistant installation types, follow the [HACS download guide](https://www.hacs.xyz/docs/use/download/download/).

After Home Assistant restarts, open **Settings -> Devices & services -> Add integration**, search for **HACS**, and complete its setup.

### 4. Add the local LLM

To use the local LLM as the conversation agent, add the Local LLM integration through HACS:

[![Open Local LLM in HACS](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?category=Integration&repository=home-llm&owner=acon96)

Source repository: [acon96/home-llm](https://github.com/acon96/home-llm)

Configure it with:

```text
Backend: OpenAI Compatible Conversations API
API hostname: BOARD_IP
API port: 8001
API path: /v1
API key: sk-local
Model name: rkllm-model
```

The API key is only a placeholder for the local server.

Select the new conversation agent in the Assist pipeline.

## Verification

Run `python3 -m unittest discover -s tests` for the model catalog checks. See [hardware tests](tests/README.md) for Wyoming checks and measurements.
