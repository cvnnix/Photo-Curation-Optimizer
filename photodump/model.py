"""Google's SigLIP 2 image model (ViT-B/32), run with nothing but NumPy.

It turns a photo into 768 numbers such that photos that look alike or show
similar things get similar numbers. PyTorch would also work, but this is 50
lines and saves a large install.
Paper: https://arxiv.org/abs/2502.14786
"""
import http.client
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://storage.googleapis.com/big_vision/siglip2/siglip2_b32_256.npz"
NAME = "siglip2_b32_256"
SIZE, PATCH = 256, 32


class _RemoteFile(io.RawIOBase):
    """A web file that can be read in pieces, so we fetch only the image half
    of the model (about 360 MB) and skip the text half (over 1 GB)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        end = min(self.size, self.pos + len(buffer))
        if end <= self.pos:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as r:
                    data = r.read()
                break
            except (OSError, http.client.HTTPException):
                if attempt == 3:
                    raise
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download(folder: Path, progress=lambda done, total: None) -> Path:
    target = folder / f"{NAME}.npz"
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    weights = {}
    # zipfile checks each array's checksum as it is read.
    with zipfile.ZipFile(io.BufferedReader(_RemoteFile(URL), 8 << 20)) as remote:
        members = [m for m in remote.infolist() if m.filename.startswith("params/img/")]
        total, done = sum(m.file_size for m in members), 0
        for m in members:
            with remote.open(m) as f:
                parts = []
                while part := f.read(4 << 20):
                    parts.append(part)
                    done += len(part)
                    progress(done, total)
            array = np.load(io.BytesIO(b"".join(parts)), allow_pickle=False)
            weights[m.filename[len("params/img/"):-len(".npy")]] = array.astype(np.float16)
    part = target.with_suffix(".part.npz")
    np.savez(part, **weights)
    part.replace(target)
    return target


class ImageModel:
    def __init__(self, file: Path):
        with np.load(file, allow_pickle=False) as z:
            self.w = {k: z[k].astype(np.float32) for k in z.files}

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        """One unit-length row of 768 numbers per image."""
        x = np.stack([np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR),
                                 dtype=np.float32) for im in images]) / 127.5 - 1
        n, side = len(x), SIZE // PATCH
        x = x.reshape(n, side, PATCH, side, PATCH, 3).swapaxes(2, 3).reshape(n, side * side, -1)
        x = x @ self.w["embedding/kernel"].reshape(-1, 768) + self.w["embedding/bias"]
        x = x + self.w["pos_embedding"]
        block = "Transformer/encoderblock"
        for i in range(12):
            y = self._norm(x, f"{block}/LayerNorm_0", i)
            x = x + self._attend(y, y, f"{block}/MultiHeadDotProductAttention_0", i)
            x = x + self._mlp(self._norm(x, f"{block}/LayerNorm_1", i), f"{block}/MlpBlock_0", i)
        x = self._norm(x, "Transformer/encoder_norm")
        # A learned query summarises the 64 patches into one vector.
        probe = np.repeat(self.w["MAPHead_0/probe"], n, axis=0)
        x = self._attend(probe, x, "MAPHead_0/MultiHeadDotProductAttention_0")
        x = x + self._mlp(self._norm(x, "MAPHead_0/LayerNorm_0"), "MAPHead_0/MlpBlock_0")
        x = x[:, 0]
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def _get(self, name, layer):
        return self.w[name] if layer is None else self.w[name][layer]

    def _norm(self, x, name, layer=None):
        centred = x - x.mean(-1, keepdims=True)
        scaled = centred / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
        return scaled * self._get(f"{name}/scale", layer) + self._get(f"{name}/bias", layer)

    def _mlp(self, x, name, layer=None):
        x = x @ self._get(f"{name}/Dense_0/kernel", layer) + self._get(f"{name}/Dense_0/bias", layer)
        x = 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))  # GELU
        return x @ self._get(f"{name}/Dense_1/kernel", layer) + self._get(f"{name}/Dense_1/bias", layer)

    def _attend(self, query, memory, name, layer=None):
        def heads(x, part):
            kernel = self._get(f"{name}/{part}/kernel", layer).reshape(768, -1)
            out = x @ kernel + self._get(f"{name}/{part}/bias", layer).reshape(-1)
            return out.reshape(*x.shape[:2], 12, 64).swapaxes(1, 2)
        q, k, v = heads(query, "query"), heads(memory, "key"), heads(memory, "value")
        scores = q @ k.swapaxes(-1, -2) / 8  # 8 = sqrt(64)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        out = (scores / scores.sum(-1, keepdims=True)) @ v
        out = out.swapaxes(1, 2).reshape(*query.shape[:2], 768)
        kernel = self._get(f"{name}/out/kernel", layer).reshape(768, 768)
        return out @ kernel + self._get(f"{name}/out/bias", layer)
