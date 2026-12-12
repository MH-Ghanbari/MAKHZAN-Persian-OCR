"""CPU PyTorch implementation of the released HPMD line recognizer.

Firouzi Daghigh & Iranpour Mobarakeh, https://arxiv.org/abs/2609.34490
Only the pinned recognition checkpoint is supported. Download it separately.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

WEIGHTS_URL = (
    "https://raw.githubusercontent.com/saeed5959/persian_handwritten_dataset/"
    "0264ebe8db3abbb622e9c0f62d9a701c7a1a0307/WS_recognition/checkpoints/recognition.safetensors"
)
WEIGHTS_SHA256 = "2f10f617d1f13ebf01fd31bf820c928b69a981f10bae70a6565ca7cdad60f4df"
HEIGHT = 120


class HPMD(nn.Module):
    """Fixed Kraken VGSL topology. Dropout layers are inactive for inference."""

    def __init__(self):
        super().__init__()
        self.conv = nn.ModuleList([
            nn.Conv2d(1, 32, (3, 13), padding=(1, 6)),
            nn.Conv2d(32, 32, (3, 13), padding=(1, 6)),
            nn.Conv2d(32, 64, (3, 9), padding=(1, 4)),
            nn.Conv2d(64, 64, (3, 9), padding=(1, 4)),
        ])
        self.rnn = nn.ModuleList(
            nn.LSTM(inputs, 200, batch_first=True, bidirectional=True)
            for inputs in (960, 400, 400)
        )
        self.out = nn.Linear(400, 197)

    def forward(self, x):
        """Map B×1×120×W ink tensors to B×floor(W/8)×197 CTC log probabilities."""
        for i, conv in enumerate(self.conv):
            x = F.relu(conv(x))
            if i < 3:
                x = F.max_pool2d(x, 2)
        # Kraken S1(1x0)1,3 puts the height index before channels.
        x = x.permute(0, 3, 2, 1).flatten(2)
        for layer in self.rnn:
            x, _ = layer(x)
        return self.out(x).log_softmax(-1)


def load_model(path):
    """Return the CPU network and its index→character codec. CTC blank is 0."""
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"Expected HPMD recognition.safetensors with SHA-256 {WEIGHTS_SHA256}")
    model = HPMD()
    with safe_open(path, framework="pt", device="cpu") as weights:
        (uid, meta), = json.loads(weights.metadata()["kraken_meta"]).items()
        codec = {label: char for char, (label,) in meta["codec"].items()}
        blocks = {
            "C_0.co": model.conv[0], "C_3.co": model.conv[1],
            "C_6.co": model.conv[2], "C_9.co": model.conv[3],
            "L_12.layer": model.rnn[0], "L_14.layer": model.rnn[1],
            "L_16.layer": model.rnn[2], "O_18.lin": model.out,
        }
        for block, layer in blocks.items():
            layer.load_state_dict({
                key: weights.get_tensor(f"{uid}.nn.{block}.{key}") for key in layer.state_dict()
            })
    return model.eval(), codec


def preprocess(image: Image.Image, scale=1.0, pad=16, dark_pad=True):
    """Scale horizontally and pad an HPMD line. The authors use max-ink padding."""
    if not math.isfinite(scale) or scale <= 0 or pad < 0:
        raise ValueError("scale must be finite and positive, pad must be nonnegative")
    width = max(1, int(image.width * HEIGHT * scale / image.height))
    if width + 2 * pad < 8:
        raise ValueError("Need at least 8 pixels after padding")
    line = image.convert("L").resize((width, HEIGHT), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(line, dtype=np.float32)) / 255
    ink = x.max() - x
    return F.pad(ink[None, None], (pad, pad), value=ink.max().item() if dark_pad else 0.0)


@torch.inference_mode()
def posterior(model, image: Image.Image, scale=1.0, pad=16, dark_pad=True):
    """Return T×197 log probabilities for one PIL image, in visual order."""
    return model(preprocess(image, scale, pad, dark_pad))[0]
