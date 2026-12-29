import json
from pathlib import Path
import unittest

from runtime.download_model import bundle


class CatalogTests(unittest.TestCase):
    def test_decoders(self):
        voices = json.loads(Path("piper/models.json").read_text())
        for soc in ("rk3576", "rk3588"):
            for record in voices:
                voice = record["voice"]
                if soc not in record["boards"]:
                    with self.assertRaises(ValueError):
                        bundle(soc, voice)
                    continue
                repo, path, files = bundle(soc, voice)
                if repo == "Piper":
                    self.assertEqual([f for f in files if f.endswith(".rknn")],
                                     [f"decoder_{soc}.rknn"])
                else:
                    self.assertTrue(path.startswith(soc + "/"))

    def test_stt(self):
        for soc in ("rk3576", "rk3588"):
            for name in ("whisper", "sensevoice"):
                _, path, files = bundle(soc, name)
                self.assertTrue(path.startswith(soc + "/"))
                self.assertTrue(any(f.endswith(".rknn") for f in files))
        with self.assertRaises(ValueError):
            bundle("rk3588", "../bad")
