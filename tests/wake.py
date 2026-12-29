"""Exercise a running Wyoming openWakeWord endpoint with 16 kHz mono PCM."""
import json
import socket
import sys
import wave
import audioop


def detect(path, model, port):
    with wave.open(path) as wav:
        pcm = audioop.ratecv(wav.readframes(wav.getnframes()), 2, 1,
                             wav.getframerate(), 16000, None)[0]
    fmt = dict(rate=16000, width=2, channels=1)
    with socket.create_connection(("127.0.0.1", port), timeout=4) as sock:
        def send(event, data, payload=b""):
            header = dict(type=event, data=data, payload_length=len(payload))
            sock.sendall(json.dumps(header).encode() + b"\n" + payload)

        send("detect", {"names": [model]})
        send("audio-start", fmt)
        data = bytes(64000) + pcm + bytes(64000)
        for i in range(0, len(data), 2560):
            send("audio-chunk", fmt, data[i:i + 2560])
        send("audio-stop", {})
        stream = sock.makefile("rb")
        header = json.loads(stream.readline())
        if header.get("data_length"):
            header["data"] = json.loads(stream.read(header["data_length"]))
        print(path, header)
        return header["type"] == "detection" and header["data"]["name"] == model


if __name__ == "__main__":
    positive, negative, model, port = sys.argv[1:]
    found = detect(positive, model, int(port))
    false_alarm = detect(negative, model, int(port))
    sys.exit(int(not found or false_alarm))
