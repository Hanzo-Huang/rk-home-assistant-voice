# Build a model package

Use Python 3.11+, Docker Buildx and an ARM64 builder or QEMU on the build machine. Run from the project root.

```sh
python3 runtime/packages.py list
python3 runtime/packages.py build stt/whisper:base-rk3588
python3 runtime/packages.py build tts/mms:fr-fr-rk3588
```

The builder reads one file from stt/models or tts/models. It downloads only that target's files directly from Hugging Face and checks each SHA256 before copying it to the image. The local build cache is dist/cache. No Hub credentials are needed for these public sources.

For a new variant of an existing backend, copy the closest TOML file. The task directory and family field determine the package name. The variant field and target board form the Docker tag. Set the model identifier, repo, full revision, and the path and artifact hashes for each supported board. Include license files or model cards. Set publish to false until redistribution and hardware checks are complete. A new architecture also needs an inference backend.

The package workflow selects only publishable variants. After verifying the rolling images for a release on main, push a vX.Y.Z Git tag to alias those same manifests with a version suffix. Do this before publishing a newer build. A local build tags them with the GHCR image name but does not push them. To transfer a local-only image to a board, use the same name in compose.yaml and load it once.

```sh
docker save --platform linux/arm64 local/tts/mms:fr-fr-rk3588 | gzip -1 | ssh "$BOARD" 'docker load'
```
