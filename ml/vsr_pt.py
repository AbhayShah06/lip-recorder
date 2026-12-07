"""Minimal PyTorch re-implementation of the Auto-AVSR visual-only encoder + CTC head ('LRS3_V_WER19.1').

Architecture re-implemented (Apache-2.0, after mpc001/auto_avsr, ESPnet-style): Conv3d(1,64,(5,7,7)) stem + ResNet18 (swish)
-> Linear(512,768) -> 12 Conformer blocks (macaron FFN, rel-pos MHA 12 heads, conv k=31, ReLU FFN 3072) -> LayerNorm -> ctc_lo(5049).
The attention decoder and multitask heads in the checkpoint are ignored (never needed for CTC).
Checkpoint is loaded ONLY with torch.load(weights_only=True); no downloaded code is executed.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PT_DIR_NAME = "pretrained_pt"


class Swish(nn.Module):
    def forward(self, x): return x * torch.sigmoid(x)


class BasicBlock(nn.Module):
    def __init__(self, inp, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, planes, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample; self.act = Swish()

    def forward(self, x):
        r = x if self.downsample is None else self.downsample(x)
        o = self.bn2(self.conv2(self.act(self.bn1(self.conv1(x)))))
        return self.act(o + r)


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        inp = 64
        def layer(planes, stride):
            nonlocal inp
            ds = None
            if stride != 1 or inp != planes:
                ds = nn.Sequential(nn.Conv2d(inp, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))
            L = [BasicBlock(inp, planes, stride, ds)]; inp = planes
            L.append(BasicBlock(inp, planes))
            return nn.Sequential(*L)
        self.layer1, self.layer2, self.layer3, self.layer4 = layer(64, 1), layer(128, 2), layer(256, 2), layer(512, 2)

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x.mean((2, 3))


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Trunk()
        self.frontend3D = nn.Sequential(nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False), nn.BatchNorm3d(64),
                                        Swish(), nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))

    def forward(self, x):                       # [B,1,T,H,W]
        B = x.shape[0]
        x = self.frontend3D(x)
        T = x.shape[2]
        x = x.transpose(1, 2).reshape(B * T, x.shape[1], x.shape[3], x.shape[4])
        return self.trunk(x).view(B, T, -1)


class FF(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.w_1 = nn.Linear(d, h); self.w_2 = nn.Linear(h, d)

    def forward(self, x): return self.w_2(torch.relu(self.w_1(x)))


class ConvModule(nn.Module):
    def __init__(self, d, k=31):
        super().__init__()
        self.pointwise_cov1 = nn.Conv1d(d, 2 * d, 1); self.depthwise_conv = nn.Conv1d(d, d, k, padding=(k - 1) // 2, groups=d)
        self.norm = nn.BatchNorm1d(d); self.pointwise_cov2 = nn.Conv1d(d, d, 1); self.act = Swish()

    def forward(self, x):
        x = F.glu(self.pointwise_cov1(x.transpose(1, 2)), dim=1)
        x = self.pointwise_cov2(self.act(self.norm(self.depthwise_conv(x))))
        return x.transpose(1, 2)


class RelMHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dk = h, d // h
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(d, d) for _ in range(4))
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(h, self.dk)); self.pos_bias_v = nn.Parameter(torch.zeros(h, self.dk))

    @staticmethod
    def rel_shift(x):                           # [B,H,T,2T-1] -> [B,H,T,T]
        B, H, T, N = x.shape
        xp = torch.cat([x.new_zeros(B, H, T, 1), x], -1).view(B, H, N + 1, T)
        return xp[:, :, 1:].reshape(B, H, T, N)[..., : N // 2 + 1]

    def forward(self, x, pos):                  # x [B,T,D], pos [1,2T-1,D]
        B, T, _ = x.shape
        q = self.linear_q(x).view(B, T, self.h, self.dk)
        k = self.linear_k(x).view(B, T, self.h, self.dk).transpose(1, 2)
        v = self.linear_v(x).view(B, T, self.h, self.dk).transpose(1, 2)
        p = self.linear_pos(pos).view(1, -1, self.h, self.dk).transpose(1, 2)
        ac = torch.matmul((q + self.pos_bias_u).transpose(1, 2), k.transpose(-2, -1))
        bd = self.rel_shift(torch.matmul((q + self.pos_bias_v).transpose(1, 2), p.transpose(-2, -1)))
        a = torch.softmax((ac + bd) / math.sqrt(self.dk), -1)
        return self.linear_out(torch.matmul(a, v).transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, d=768, h=12, ff=3072):
        super().__init__()
        self.self_attn = RelMHA(d, h); self.feed_forward = FF(d, ff); self.feed_forward_macaron = FF(d, ff)
        self.conv_module = ConvModule(d)
        self.norm_ff, self.norm_mha, self.norm_ff_macaron, self.norm_conv, self.norm_final = (nn.LayerNorm(d, eps=1e-5) for _ in range(5))
        self.drop = nn.Dropout(0.1)

    def forward(self, x, pos):
        x = x + 0.5 * self.drop(self.feed_forward_macaron(self.norm_ff_macaron(x)))
        x = x + self.drop(self.self_attn(self.norm_mha(x), pos))
        x = x + self.drop(self.conv_module(self.norm_conv(x)))
        x = x + 0.5 * self.drop(self.feed_forward(self.norm_ff(x)))
        return self.norm_final(x)


def rel_pos_emb(T, d=768, device=None):
    """ESPnet RelPositionalEncoding table slice for length T: [1, 2T-1, d] (positions T-1 ... 0 ... -(T-1))."""
    pos = torch.arange(0, T, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32, device=device) * -(math.log(10000.0) / d))
    pp = torch.zeros(T, d, device=device); pn = torch.zeros(T, d, device=device)
    pp[:, 0::2] = torch.sin(pos * div); pp[:, 1::2] = torch.cos(pos * div)
    pn[:, 0::2] = torch.sin(-pos * div); pn[:, 1::2] = torch.cos(-pos * div)
    return torch.cat([torch.flip(pp, [0]), pn[1:]], 0).unsqueeze(0)


class VSR(nn.Module):
    NB = 12

    def __init__(self):
        super().__init__()
        self.frontend = Frontend()
        self.embed = nn.ModuleList([nn.Linear(512, 768)])
        self.encoders = nn.ModuleList([Block() for _ in range(self.NB)])
        self.after_norm = nn.LayerNorm(768, eps=1e-5)
        self.ctc_lo = nn.Linear(768, 5049)

    # --- stages, so the top blocks can be trained on cached intermediate activations
    def stem(self, video):                      # [B,1,T,88,88] normalised -> [B,T,768] (x*sqrt(d) applied)
        return self.embed[0](self.frontend(video)) * math.sqrt(768)

    def run_blocks(self, x, lo, hi):
        pos = rel_pos_emb(x.shape[1], device=x.device)
        for b in self.encoders[lo:hi]:
            x = b(x, pos)
        return x

    def features(self, video):
        return self.after_norm(self.run_blocks(self.stem(video), 0, self.NB))

    def forward(self, video):
        f = self.features(video)
        return f, torch.log_softmax(self.ctc_lo(f), -1)


def load_pretrained(path):
    """Strictly load the official checkpoint (weights_only=True). Returns eval-mode VSR."""
    sd = torch.load(str(path), weights_only=True, map_location="cpu")
    new = {}
    for k, v in sd.items():
        if k.startswith("decoder.") or k.endswith("num_batches_tracked"):
            continue
        new[k[len("encoder."):] if k.startswith("encoder.") else k.replace("ctc.ctc_lo", "ctc_lo", 1)] = v
    m = VSR()
    res = m.load_state_dict(new, strict=False)
    missing = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")]
    if missing or res.unexpected_keys:
        raise RuntimeError(f"state dict mismatch: missing={missing[:5]} unexpected={res.unexpected_keys[:5]}")
    return m.eval()


def preprocess(crops88_uint8):
    """uint8 [T,88,88] numpy -> float tensor [1,1,T,88,88] (same normalisation as encoder.py)."""
    import numpy as np
    x = (np.asarray(crops88_uint8, np.float32) / 255.0 - 0.421) / 0.165
    return torch.from_numpy(x)[None, None]
