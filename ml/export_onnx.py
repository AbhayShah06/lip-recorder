"""Prepare the ONNX encoder: download (optional), expose the 768-d encoder output, time providers.

  python export_onnx.py --download      # fetch the community int8 ONNX of Auto-AVSR LRS3_V_WER19.1 (203 MB) and the MediaPipe face model (4 MB)
  python export_onnx.py --time --providers CPUExecutionProvider DmlExecutionProvider

We do NOT export from PyTorch ourselves: the int8 ONNX already exists (docs/models.md). We patch it so the
tensor after the final encoder LayerNorm is a second output named 'features'.
"""
import argparse, hashlib, os, time, urllib.request
from pathlib import Path
import numpy as np
from common import PRETRAINED, ENC_RAW, ENC_FEAT, TOKENS, ROOT, find_ffmpeg

FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
FACE_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HF = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/"
SHA = "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b"
FEAT_TENSOR = "/encoder/after_norm/LayerNormalization_output_0"


def download():
    PRETRAINED.mkdir(parents=True, exist_ok=True)
    for f in ("lipread_ctc.int8.onnx", "tokens.json", "quantization.json"):
        if not (PRETRAINED / f).exists():
            print("downloading", f); urllib.request.urlretrieve(HF + f, PRETRAINED / f)
    if not (PRETRAINED / "face_landmarker.task").exists():
        print("downloading face_landmarker.task"); urllib.request.urlretrieve(FACE_URL, PRETRAINED / "face_landmarker.task")
    h = hashlib.sha256(ENC_RAW.read_bytes()).hexdigest()
    assert h == SHA, f"sha256 mismatch {h}"
    get_ffmpeg()


def get_ffmpeg():
    """Windows only: if ffmpeg and ffprobe are not found, fetch a build into resources/bin (about 115 MB)."""
    if os.name != "nt" or (find_ffmpeg() and find_ffmpeg("ffprobe")):
        return
    import tempfile, zipfile
    dest = ROOT / "resources" / "bin"
    dest.mkdir(parents=True, exist_ok=True)
    print("downloading ffmpeg (about 115 MB)")
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "ffmpeg.zip"
        urllib.request.urlretrieve(FFMPEG_URL, z)
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.endswith(("/bin/ffmpeg.exe", "/bin/ffprobe.exe")):
                    (dest / Path(n).name).write_bytes(zf.read(n))
    print("ffmpeg ->", dest)


def patch():
    import onnx
    m = onnx.load(str(ENC_RAW))
    if not any(o.name == "features" for o in m.graph.output):
        assert any(FEAT_TENSOR in n.output for n in m.graph.node), 'feature tensor not found'
        m.graph.node.append(onnx.helper.make_node("Identity", [FEAT_TENSOR], ["features"], name="expose_features"))
        m.graph.output.insert(0, onnx.helper.make_tensor_value_info("features", onnx.TensorProto.FLOAT, [1, "T", 768]))
    onnx.save(m, str(ENC_FEAT))
    return ENC_FEAT


def time_it(providers, T=250, runs=3):
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prov = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
    print("available:", avail, "using:", prov)
    from encoder import Encoder
    e = Encoder(providers=prov)
    x = np.random.randint(0, 255, (T, 88, 88), dtype=np.uint8)
    e.encode(x)
    t = time.time()
    for _ in range(runs): e.encode(x)
    dt = (time.time() - t) / runs
    print(f"{T} frames ({T/25:.0f}s of video): {dt:.2f}s -> {T/25/dt:.1f}x realtime")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true"); ap.add_argument("--time", action="store_true")
    ap.add_argument("--providers", nargs="+", default=["CPUExecutionProvider"])
    a = ap.parse_args()
    if a.download: download()
    if not ENC_FEAT.exists(): print("patched ->", patch())
    if a.time: time_it(a.providers)
