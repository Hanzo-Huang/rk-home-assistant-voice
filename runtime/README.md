# Build a model package

Use Python 3.11+, Docker Buildx and an ARM64 builder or QEMU on the build machine. Run from the project root.

```sh
python3 runtime/packages.py list
python3 runtime/packages.py build rk3588-whisper-base
python3 runtime/packages.py build rk3588-mms-fr-fr
```

The builder reads one file from stt/models or tts/models. It downloads only that target's files directly from Hugging Face and checks each SHA256 before copying it to the image. The local build cache is dist/cache. No Hub credentials are needed for these public sources.

For a new variant of an existing backend, copy the closest TOML file. Its filename determines the Docker tag suffix. Set the model identifier, repo, full revision, and the path and artifact hashes for each supported board. Include license files or model cards. Set publish to false until redistribution and hardware checks are complete. A new architecture also needs an inference backend.

The package workflow selects only publishable variants. A local build tags them with the GHCR image name but does not push them. To transfer a local-only image to a board, use the same name in compose.yaml and load it once.

```sh
docker save --platform linux/arm64 local/tts:rk3588-mms-fr-fr | gzip -1 | ssh "$BOARD" 'docker load'
```
