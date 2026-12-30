# Wake-word models

Both boards run the same ARM64 Wyoming openWakeWord image. Its five built-in classifiers live at `/usr/src/.venv/lib/python3.11/site-packages/pyopen_wakeword/models/` alongside the shared mel spectrogram and embedding models.

| Assist selection | Bundled file |
| --- | --- |
| Okay Nabu | okay_nabu.tflite |
| Hey Jarvis | hey_jarvis.tflite |
| Alexa | alexa.tflite |
| Hey Mycroft | hey_mycroft.tflite |
| Hey Rhasspy | hey_rhasspy.tflite |

Home Assistant requests the selected wake word over Wyoming. To add a compatible custom model, place its .tflite file under `wake/custom/` next to the Compose file. Docker mounts this directory read-only at `/custom`. Run `docker compose restart wake`, then choose the word in Assist.

The default threshold is 0.5 with two activations and a two-second cooldown. For missed detections try a trigger level of 1. For accidental detections raise the threshold gradually. After editing the wake command in compose.yaml, run `docker compose up -d wake`.
