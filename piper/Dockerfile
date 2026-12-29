ARG SOC=rk3576
ARG PIPER_VOICE=en_US-amy-medium
FROM --platform=$BUILDPLATFORM python:3.11-slim-bookworm AS models
ARG SOC
ARG PIPER_VOICE
COPY runtime/download_model.py piper/models.json /
RUN python /download_model.py --soc "$SOC" --model "$PIPER_VOICE" --output /model

FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        espeak-ng \
        espeak-ng-data \
        libatomic1 \
        libdrm2 \
        libgomp1 \
        libsndfile1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY runtime/lib/librknnrt.so /usr/lib/librknnrt.so

COPY piper/requirements.txt /app/requirements.txt
COPY runtime/wheels/rknn_toolkit_lite2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl /tmp/rknn_toolkit_lite2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
RUN python -m pip install --upgrade pip \
    && python -m pip install /tmp/rknn_toolkit_lite2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl \
    && python -m pip install -r /app/requirements.txt \
    && rm -f /tmp/rknn_toolkit_lite2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl

COPY piper/*.py /app/
COPY --from=models /model /app/model
ARG SOC
ARG PIPER_VOICE
ENV PIPER_VOICE=$PIPER_VOICE SOC=$SOC OPENBLAS_NUM_THREADS=1

EXPOSE 10200

CMD ["python", "/app/wyoming_service.py", "--model-dir", "/app/model", "--uri", "tcp://0.0.0.0:10200"]
