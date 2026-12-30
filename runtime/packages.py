"""List and build self-contained ARM64 Wyoming images from pinned Hub artifacts."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "hanzo-huang/rk3576-home-assistant-voice"


def packages():
    for task in ("stt", "tts"):
        for path in sorted((ROOT / task / "models").glob("[a-z]*.toml")):
            spec = tomllib.loads(path.read_text())
            if not re.fullmatch(r"[a-f0-9]{40}", spec["revision"]):
                raise ValueError(f"Pin a full Hugging Face revision in {path}")
            for soc, target in spec["targets"].items():
                if soc not in ("rk3576", "rk3588") or not target["artifacts"]:
                    raise ValueError(f"Invalid target {soc} in {path}")
                yield task, soc, f"{soc}-{path.stem}", spec, target


def verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def fetch(url, dest, digest):
    if verified(dest, digest):
        return
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / "download"
                with urlopen(url, timeout=180) as response, part.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if not verified(part, digest):
                    raise ValueError(f"SHA256 mismatch for {url}")
                part.replace(dest)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def build(task, soc, tag, spec, target, cache):
    cache.mkdir(exist_ok=True, parents=True)
    base = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{target['path']}"
    with tempfile.TemporaryDirectory() as directory:
        for name, digest in target["artifacts"].items():
            if Path(name).name != name or not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError(f"Invalid artifact {name} in {tag}")
            fetch(f"{base}/{name}", cache / digest, digest)
            shutil.copyfile(cache / digest, Path(directory) / name)
        image = f"ghcr.io/{REPO}/{task}:{tag}" if spec["publish"] else f"local/{task}:{tag}"
        subprocess.run([
            "docker", "buildx", "build", "--platform", "linux/arm64", "--load",
            "--build-context", f"weights={directory}", "--build-arg", f"SOC={soc}",
            "--build-arg", f"MODEL={spec['model']}", "--tag", image,
            "--label", f"org.opencontainers.image.source=https://github.com/{REPO}",
            "--label", f"org.opencontainers.image.description={tag} Wyoming {task.upper()}",
            "--file", f"{task}/Dockerfile", ".",
        ], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "build"))
    parser.add_argument("tag", nargs="?")
    parser.add_argument("--cache", type=Path, default=ROOT / "dist" / "cache")
    args = parser.parse_args()
    for task, soc, tag, spec, target in packages():
        if args.command == "list":
            print(task, tag, "package" if spec["publish"] else "local")
        elif args.tag == tag:
            build(task, soc, tag, spec, target, args.cache)
            return
    if args.command == "build":
        parser.error("Specify a tag from the list command")


if __name__ == "__main__":
    main()
