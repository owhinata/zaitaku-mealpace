"""Experimental CNN architectures of the M4 detector (r63_train.py --arch;
xiao-esp32s3's m4_variant.py --arch, docs/decisions/0053).

The M4 CNN (`base`, compare._make_net / features_np.cnn_forward) sees a
(98 frames x 40 mel) window through three 3x3 convolutions (receptive field
18 frames) and a global mean, which does not keep how long a sound lasts.
The other architectures keep the three convolution stages and change what
follows, so that the head can use duration:

  base  conv1..conv3 (1->8->16->32, 3x3, ReLU, max-pool 2 after the first
        two), mean over time and frequency -> linear (32 -> 1).
  mm    base's convolutions; mean over frequency, then over time the
        concatenation [mean, max] (64) -> linear. The max says that an event
        exists, the mean grows with its duration.
  t4mm  base's convolutions, then max-pool 2 and conv4 (32->32, 3x3, ReLU)
        (receptive field 38 frames); head as mm.
  tcmm  base's convolutions; mean over frequency -> (B, 32, T'); two 1-D
        convolutions over time (kernel 5, 32->32, ReLU; the second with
        dilation 2) (receptive field 66 frames); head as mm.

Training is compare.cnn_fit with make_net (same optimiser, epochs, batch,
seeds, pos_weight, determinism and threads); scoring is compare.cnn_score
with the numpy forward of this module (agrees with PyTorch to float
rounding; test_m4_arch).

Saved model: the experimental config string is the variant's config with
" arch=NAME" appended (only for a non-base architecture, so base files stay
those of m4_compare / m4_variant). m4_infer.parse_config accepts only
" arch=t4mm" (the R63 candidate, docs/decisions/0053; plan #63 step 5) and
rejects mm and tcmm, so a t4mm file loads in the device inference path and
the others do not. The t4mm forward is features_np.t4mm_forward (shared
with the device; forward here calls it). load_model / model_prob here read
every kind (a base file through m4_infer unchanged).
"""

from __future__ import annotations
from pathlib import Path

import numpy as np

import features_np, m4_infer, postprocess

BASE = "base"
ARCHS = (BASE, "mm", "t4mm", "tcmm")
ARCH_DESC = {
    BASE: "conv 1->8->16->32 (3x3), mean over time and frequency -> linear",
    "mm": "conv 1->8->16->32 (3x3), mean over frequency, [mean, max] over time -> linear",
    "t4mm": "conv 1->8->16->32 (3x3), max-pool 2, conv4 32->32 (3x3), mean over "
            "frequency, [mean, max] over time -> linear",
    "tcmm": "conv 1->8->16->32 (3x3), mean over frequency, 1-D conv over time "
            "32->32 (kernel 5, dilation 1 and 2), [mean, max] over time -> linear",
}
TC_KERNEL = 5
TC_DILATIONS = (1, 2)
CONFIG_TAG = "arch="
SCORE_BATCH = 256  # compare.CNN_SCORE_BATCH / m4_infer.model_prob's batch


def check_arch(arch: str) -> str:
    if arch not in ARCHS:
        raise ValueError(f"arch is one of {', '.join(ARCHS)}: {arch!r}")
    return arch


def shapes(arch: str) -> dict:
    """Parameter name -> shape (PyTorch state_dict names) of arch."""
    check_arch(arch)
    if arch == BASE:
        return dict(m4_infer.CNN_SHAPES)
    c = features_np.CNN_CONV[-1][1]  # 32
    out = {k: v for k, v in m4_infer.CNN_SHAPES.items() if k.startswith("conv")}
    if arch == "t4mm":
        out["conv4.weight"] = (c, c, 3, 3)
        out["conv4.bias"] = (c,)
    elif arch == "tcmm":
        for k in range(len(TC_DILATIONS)):
            out[f"tconv{k + 1}.weight"] = (c, c, TC_KERNEL)
            out[f"tconv{k + 1}.bias"] = (c,)
    out["fc.weight"] = (1, 2 * c)
    out["fc.bias"] = (1,)
    return out


def param_count(arch: str) -> int:
    return int(sum(np.prod(s) for s in shapes(arch).values()))


def describe(arch: str) -> str:
    """One report line's text: name, structure and parameter count."""
    return f"{arch} ({param_count(arch)} parameters): {ARCH_DESC[arch]}"


# --- PyTorch (training) ---


def make_net(torch, arch: str):
    """The network of arch (base: compare._make_net, unchanged)."""
    import compare

    check_arch(arch)
    if arch == BASE:
        return compare._make_net(torch)
    nn = torch.nn
    (a, b), (c, d), (e, f) = features_np.CNN_CONV

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(a, b, 3, padding=1)
            self.conv2 = nn.Conv2d(c, d, 3, padding=1)
            self.conv3 = nn.Conv2d(e, f, 3, padding=1)
            if arch == "t4mm":
                self.conv4 = nn.Conv2d(f, f, 3, padding=1)
            elif arch == "tcmm":
                for k, dil in enumerate(TC_DILATIONS):
                    setattr(self, f"tconv{k + 1}", nn.Conv1d(
                        f, f, TC_KERNEL, padding=dil * (TC_KERNEL - 1) // 2,
                        dilation=dil,
                    ))
            self.fc = nn.Linear(2 * f, 1)

        def forward(self, x):  # x (B, 98, 40) -> logit (B,)
            x = x[:, None]
            x = nn.functional.max_pool2d(torch.relu(self.conv1(x)), 2)
            x = nn.functional.max_pool2d(torch.relu(self.conv2(x)), 2)
            x = torch.relu(self.conv3(x))  # (B, 32, T', F')
            if arch == "t4mm":
                x = torch.relu(self.conv4(nn.functional.max_pool2d(x, 2)))
            x = x.mean(dim=3)  # (B, 32, T')
            if arch == "tcmm":
                for k in range(len(TC_DILATIONS)):
                    x = torch.relu(getattr(self, f"tconv{k + 1}")(x))
            g = torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=1)  # (B, 64)
            return self.fc(g)[:, 0]

    return Net()


def arch_fit(arch: str):
    """A fit(data, where, seed, sample_weight=None) for m4_compare.Trainer:
    compare.cnn_fit with the network of arch."""
    import compare

    check_arch(arch)
    if arch == BASE:
        return compare.cnn_fit

    def fit(data, where, seed, sample_weight=None):
        return compare.cnn_fit(
            data, where, seed, sample_weight,
            make_net=lambda torch: make_net(torch, arch),
        )

    return fit


def arch_score(arch: str):
    """A score(model, d) for m4_compare.Trainer: compare.cnn_score with the
    numpy forward of arch."""
    import compare

    check_arch(arch)
    if arch == BASE:
        return compare.cnn_score

    def score(model, d):
        return compare.cnn_score(model, d, forward=lambda p, Z: forward(arch, p, Z))

    return score


# --- numpy (scoring) ---


def _conv1d(x: np.ndarray, W: np.ndarray, b: np.ndarray, dil: int) -> np.ndarray:
    """x (B, Ci, T), W (Co, Ci, K) -> (B, Co, T); zero padding dil * (K - 1) / 2,
    cross-correlation (torch.nn.Conv1d)."""
    B, Ci, T = x.shape
    K = W.shape[2]
    p = dil * (K - 1) // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p)))
    cols = np.stack([xp[:, :, dil * k : dil * k + T] for k in range(K)], axis=2)
    # cols (B, Ci, K, T) -> (B, Ci * K, T), the order of W's (Ci, K)
    out = W.reshape(W.shape[0], -1) @ cols.reshape(B, Ci * K, T)
    return out + b[None, :, None]


def forward(arch: str, params, M: np.ndarray) -> np.ndarray:
    """Probabilities (B,) of normalised windows M (B, 98, 40) by the network
    of arch (base: features_np.cnn_forward, unchanged)."""
    check_arch(arch)
    if arch == BASE:
        return features_np.cnn_forward(params, M)
    if arch == "t4mm":
        # the device's forward (shared with m4_infer; one implementation)
        return features_np.t4mm_forward(params, M)
    x = np.asarray(M, dtype=np.float32)[:, None, :, :]
    for k in range(3):
        x = features_np._conv3x3(
            x, params[f"conv{k + 1}.weight"], params[f"conv{k + 1}.bias"]
        )
        x = np.maximum(x, 0.0)
        if k < 2:
            x = features_np._maxpool2(x)
    x = x.mean(axis=3)  # (B, 32, T')
    if arch == "tcmm":
        for k, dil in enumerate(TC_DILATIONS):
            x = np.maximum(_conv1d(
                x, params[f"tconv{k + 1}.weight"], params[f"tconv{k + 1}.bias"], dil
            ), 0.0)
    g = np.concatenate((x.mean(axis=2), x.max(axis=2)), axis=1)  # (B, 64)
    z = g @ params["fc.weight"].T[:, 0] + params["fc.bias"][0]
    return 1.0 / (1.0 + np.exp(-z.astype(np.float64)))


def random_params(arch: str, rng) -> dict:
    """Random float32 parameters of arch (tests)."""
    if arch == BASE:
        return features_np.random_cnn(rng)
    return {
        k: rng.normal(0, 0.1 if k.endswith("weight") else 0.05, s).astype(np.float32)
        for k, s in shapes(arch).items()
    }


# --- config string and saved models ---


def arch_config(config: str, arch: str) -> str:
    """config with " arch=NAME" appended for a non-base arch."""
    check_arch(arch)
    return config if arch == BASE else f"{config} {CONFIG_TAG}{arch}"


def split_config(text: str) -> tuple:
    """(config without the arch, arch). A trailing " arch=NAME" must name a
    non-base architecture (ValueError otherwise); the rest is for
    m4_infer.parse_config."""
    head, sep, last = str(text).rpartition(" ")
    if sep and last.startswith(CONFIG_TAG):
        arch = last[len(CONFIG_TAG):]
        if arch not in ARCHS or arch == BASE:
            raise ValueError(f"unknown arch in the config: {text!r}")
        return head, arch
    return str(text), BASE


def parse_config(text: str) -> dict:
    """m4_infer.parse_config of the config without the arch (a CNN config
    when the arch is not base), plus "arch"."""
    base, arch = split_config(text)
    cfg = m4_infer.parse_config(base)
    if arch != BASE and cfg["kind"] != "cnn":
        raise ValueError(f"arch needs a CNN config: {text!r}")
    return {**cfg, "arch": arch}


def _expected_keys(cfg: dict, arch: str) -> dict:
    keys = {"config": ((), "U"), "format": ((), "i")}
    for s in cfg["seeds"]:
        for k, shp in shapes(arch).items():
            keys[f"s{s}/{k}"] = (shp, "f4")
        keys[f"s{s}/mean"] = ((m4_infer.N_MEL,), "f8")
        keys[f"s{s}/std"] = ((m4_infer.N_MEL,), "f8")
    return keys


def check_arrays(a: dict) -> tuple:
    """(cfg of m4_infer.parse_config, arch) of a model's arrays; stops when a
    key, shape or type is not that of the config's arch (base: through
    m4_infer._check_arrays)."""
    if "config" not in a:
        raise SystemExit("the model file has no config")
    try:
        _, arch = split_config(str(a["config"]))
        if arch == BASE:
            return m4_infer._check_arrays(a), BASE
        cfg = parse_config(str(a["config"]))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    cfg = {k: v for k, v in cfg.items() if k != "arch"}
    want = _expected_keys(cfg, arch)
    if set(a) != set(want):
        raise SystemExit(
            f"model keys differ (missing: {sorted(set(want) - set(a))}, "
            f"extra: {sorted(set(a) - set(want))})"
        )
    for k, (shp, kind) in want.items():
        v = a[k]
        if v.shape != shp:
            raise SystemExit(f"model array {k}: shape {v.shape} ({shp})")
        if kind == "U":
            ok = v.dtype.kind == "U"
        elif kind == "i":
            ok = v.dtype.kind == "i" and int(v) == m4_infer.MODEL_FORMAT
        else:
            ok = v.dtype == np.dtype(kind)
        if not ok:
            raise SystemExit(f"model array {k}: type {v.dtype}")
    return cfg, arch


def load_model(path: Path) -> dict:
    """m4_infer.load_model's dict plus "arch". A base file is read by
    m4_infer.load_model itself; another arch's file is checked against that
    arch's shapes (no allow_pickle)."""
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    if "config" in a and split_config(str(a["config"]))[1] == BASE:
        return {**m4_infer.load_model(path), "arch": BASE}
    cfg, arch = check_arrays(a)
    return {"config": str(a["config"]), "cfg": cfg, "arrays": a, "arch": arch}


def model_prob(model: dict, X: np.ndarray) -> np.ndarray:
    """Probabilities of the windows X (mean over the seeds): m4_infer.model_prob
    for a base model, the same steps with forward of the model's arch
    otherwise."""
    arch = model.get("arch", BASE)
    if arch == BASE:
        return m4_infer.model_prob(model, X)
    cfg, a = model["cfg"], model["arrays"]
    X = np.asarray(X)
    probs = []
    for s in cfg["seeds"]:
        params = {k: a[f"s{s}/{k}"] for k in shapes(arch)}
        mean, std = a[f"s{s}/mean"], a[f"s{s}/std"]
        p = np.zeros(len(X))
        for k in range(0, len(X), SCORE_BATCH):
            Z = ((X[k : k + SCORE_BATCH] - mean) / std).astype(np.float32)
            p[k : k + SCORE_BATCH] = forward(arch, params, Z)
        probs.append(p)
    return probs[0] if len(probs) == 1 else postprocess.ensemble_mean(probs)


def model_arrays(config: str, models) -> dict:
    """The arrays to save of a CNN config with arch (models: seed ->
    compare.CnnModel); base is m4_compare.model_arrays."""
    if split_config(config)[1] == BASE:
        import m4_compare

        return m4_compare.model_arrays(config, models)
    cfg = parse_config(config)
    arch = cfg["arch"]
    a = {"config": np.array(config), "format": np.array(m4_infer.MODEL_FORMAT)}
    for s in cfg["seeds"]:
        m = models[s]
        for k in shapes(arch):
            a[f"s{s}/{k}"] = np.asarray(m.params[k], np.float32)
        a[f"s{s}/mean"] = np.asarray(m.mean, np.float64)
        a[f"s{s}/std"] = np.asarray(m.std, np.float64)
    return a


def save_model(path: Path, config: str, models) -> None:
    a = model_arrays(config, models)
    check_arrays(a)
    with open(path, "wb") as f:
        np.savez(f, **a)
