"""
dr_model.py  —  NutrientTransformer v2 (PyTorch part)
=====================================================
Same idea as Stage 2 (7-day sequence + static features -> two risk heads) with these changes:
  * the size of the network is stored INSIDE the checkpoint -> no more "size mismatch" errors
  * the model outputs logits only; probabilities are calibrated afterwards (isotonic)
  * Integrated Gradients baseline is the AVERAGE diet (zeros in standardised space)
    — the old docstring wrongly called it a "zero-nutrient diet".
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from dr_core import NUT_COLS, SEQ_LEN, simulate_weeks

N_NUT = len(NUT_COLS)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=SEQ_LEN, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class NutrientTransformer(nn.Module):
    def __init__(self, n_static, n_nutrients=N_NUT, d_model=64, nhead=4, num_layers=2,
                 d_ff=128, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(n_nutrients, d_model), nn.LayerNorm(d_model))
        self.pos_enc = SinusoidalPositionalEncoding(d_model, SEQ_LEN, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers,
                                                 norm=nn.LayerNorm(d_model),
                                                 enable_nested_tensor=False)
        self.static_enc = nn.Sequential(
            nn.Linear(n_static, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(32, 32), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(d_model + 32, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(dropout * 0.5))
        self.diabetes_head = nn.Linear(32, 1)
        self.hypertension_head = nn.Linear(32, 1)

    def forward(self, seq, static):
        x = self.transformer(self.pos_enc(self.input_proj(seq)))
        shared = self.fusion(torch.cat([x.mean(dim=1), self.static_enc(static)], dim=1))
        return self.diabetes_head(shared).squeeze(-1), self.hypertension_head(shared).squeeze(-1)


def build_model(cfg, n_static):
    return NutrientTransformer(
        n_static=n_static, d_model=cfg["d_model"], nhead=cfg["nhead"],
        num_layers=cfg["num_layers"], d_ff=cfg["d_ff"], dropout=cfg["dropout"])


def save_checkpoint(path, model, cfg, n_static, extra=None):
    torch.save({"model_state": model.state_dict(), "cfg": dict(cfg),
                "n_static": int(n_static), **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["cfg"], ck["n_static"]).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, ck


def make_weeks(prep, avg_raw, seed, days=SEQ_LEN, sigma_shared=None, sigma_each=None,
               sigma_scale=None):
    """Raw averages -> standardised (N, days, 20) simulated weeks with a fixed seed."""
    kw = {"sigma_scale": sigma_scale}
    if sigma_shared is not None:
        kw["sigma_shared"] = sigma_shared
    if sigma_each is not None:
        kw["sigma_each"] = sigma_each
    weeks = simulate_weeks(avg_raw, np.random.default_rng(seed), days=days, **kw)
    return prep.scale_nutrients(weeks)


@torch.no_grad()
def predict_logits(model, seq, static, device="cpu", batch=1024):
    model.eval()
    out_dm, out_htn = [], []
    for i in range(0, len(seq), batch):
        s = torch.from_numpy(np.ascontiguousarray(seq[i:i + batch])).to(device)
        t = torch.from_numpy(np.ascontiguousarray(static[i:i + batch])).to(device)
        d, h = model(s, t)
        out_dm.append(d.cpu().numpy())
        out_htn.append(h.cpu().numpy())
    return np.concatenate(out_dm), np.concatenate(out_htn)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict_proba_tta(model, prep, avg_raw, static, seeds, cfg, device="cpu"):
    """Average the probability over several simulated weeks (same weekly mean, different days)."""
    pd_, ph_ = [], []
    for s in seeds:
        seq = make_weeks(prep, avg_raw, s, cfg.get("days", SEQ_LEN),
                         cfg.get("sigma_shared"), cfg.get("sigma_each"))
        d, h = predict_logits(model, seq, static, device)
        pd_.append(sigmoid(d)); ph_.append(sigmoid(h))
    return np.mean(pd_, axis=0), np.mean(ph_, axis=0)


def integrated_gradients(model, seq, static, target="diabetes", steps=32, device="cpu"):
    """
    Integrated Gradients on the standardised sequence.
    Baseline = zeros = the AVERAGE training diet.  Returns (N, 7, 20) contributions to the
    LOGIT (the model's raw output) relative to that average diet.
    """
    model.eval()
    seq = torch.from_numpy(np.ascontiguousarray(seq)).float().to(device)
    sta = torch.from_numpy(np.ascontiguousarray(static)).float().to(device)
    base = torch.zeros_like(seq)
    total = torch.zeros_like(seq)
    for a in torch.linspace(0.0, 1.0, steps):
        x = (base + a * (seq - base)).requires_grad_(True)
        d, h = model(x, sta)
        out = d.sum() if target == "diabetes" else h.sum()
        total += torch.autograd.grad(out, x)[0]
    return ((seq - base) * total / steps).detach().cpu().numpy()