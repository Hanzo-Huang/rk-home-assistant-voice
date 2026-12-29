#!/usr/bin/env python3
"""Download one pinned speech bundle for a specific Rockchip board."""

import argparse
import json
import shutil
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


CATALOG = Path(__file__).with_name("models.json")
if not CATALOG.exists():
    CATALOG = Path(__file__).resolve().parents[1] / "piper" / "models.json"

REVISIONS = {
    "Whisper": "50d4e60419fcfbb512445b7023404e077b1951ea",
    "SenseVoice": "9c0ef5251aaa8f28c0d845131403776d42375b43",
    "Piper": "3f7ad8508994cdc6d1c01c762ba82cf02d331833",
    "MMS-TTS": "a0f29242bb224239cf94441c480134c329aa2ad4",
}


def bundle(soc, model):
    if model == "whisper":
        return "Whisper", f"{soc}/base/multilingual", [
            "encoder.rknn", "decoder.rknn", "mel_80_filters.txt", "vocab_zh.txt",
            "LICENSE-Apache-2.0.txt", "LICENSE-Whisper-MIT.txt", "README.md"]
    if model == "sensevoice":
        return "SenseVoice", f"{soc}/small/multilingual", [
            f"sense-voice-encoder.{soc}.fp16-scaled.rknn", "embedding.npy", "am.mvn",
            "chn_jpn_yue_eng_ko_spectok.bpe.model", "LICENSE-FunASR-Model-License.txt", "README.md"]
    mms = {"es_ES-mms": "spa", "fr_FR-mms": "fra"}
    if model in mms:
        return "MMS-TTS", f"{soc}/{mms[model]}/hybrid-v1", [
            "encoder.onnx", "decoder.rknn", "config.json", "runtime.json", "vocab.json", "README.md"]
    catalog = json.loads(CATALOG.read_text())
    for voice in catalog:
        if model == voice["voice"] and soc in voice["boards"]:
            return "Piper", voice["path"], [
                "encoder.onnx", f"decoder_{soc}.rknn", "config.json", "MODEL_CARD"]
    raise ValueError(f"No {model} model for {soc}")


def download_model(soc, model, output):
    repo, path, files = bundle(soc, model)
    url = f"https://huggingface.co/HanzoHuang/{repo}-RKNN2/resolve/{REVISIONS[repo]}/{path}"
    output.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = output / name
        temporary = output / f"{name}.part"
        for attempt in range(3):
            try:
                print(f"Downloading {name} (attempt {attempt + 1}/3)", flush=True)
                with urlopen(f"{url.rstrip('/')}/{name}", timeout=120) as response:
                    with temporary.open("wb") as destination:
                        shutil.copyfileobj(response, destination)
                if temporary.stat().st_size == 0:
                    raise ValueError(f"Empty model file: {name}")
                if name.endswith(".json"):
                    with temporary.open(encoding="utf-8") as config_file:
                        json.load(config_file)
                temporary.replace(target)
                print(f"Downloaded {name}: {target.stat().st_size} bytes", flush=True)
                break
            except (OSError, URLError, ValueError):
                temporary.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soc", choices=["rk3576", "rk3588"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    download_model(args.soc, args.model, args.output)
