"""I3 の突き合わせ（Issue #64、plan #64 の 5 節 1、docs/decisions/0054）: ブランチの
postprocess・led_rule・m4_infer の既定の経路が、main のチェックアウトのものと同じ結果を
出すことを、別々の Python のプロセスで確かめる。

- main のチェックアウトの場所: 環境変数 ZM_MAIN_CHECKOUT。無ければ、このワークツリーの
  git の共通ディレクトリの親（git rev-parse --git-common-dir。読むだけ）。見つからない、
  またはこのチェックアウト自身なら skip する。
- main のチェックアウトには書かない: 配る一覧（device/unoq/DEPLOY_FILES。リンクは
  analysis/ の中身）を読んで一時ディレクトリに写し、そこで -B と
  PYTHONDONTWRITEBYTECODE=1 で動かす。ワークツリーの側も同じ形で写す（1 つの
  プロセスで両方を混ぜない。m4_infer は features_np・led_rule・postprocess を
  普通の名前で import するため）。
- 入力は決まった種の乱数（確率の列・陽性の列・16 kHz の信号）だけ。data/ は使わない。
- 比べるのは、各項目の結果（float は float.hex で丸めずに）の JSON の sha256 と、
  例外の文と定数。値そのものは表示しない。

.venv/bin/python -B -m unittest discover -s analysis
"""

from __future__ import annotations
import json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main_checkout() -> Path | None:
    """main のチェックアウト（無ければ None）。"""
    env = os.environ.get("ZM_MAIN_CHECKOUT")
    if env:
        p = Path(env)
    else:
        try:
            r = subprocess.run(
                [
                    "git",
                    "-C",
                    str(ROOT),
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-common-dir",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0 or not r.stdout.strip():
            return None
        p = Path(r.stdout.strip()).parent
    if not (p / "device" / "unoq" / "DEPLOY_FILES").is_file():
        return None
    if p.resolve() == ROOT.resolve():
        return None
    return p


def copy_deploy(src_root: Path, dst: Path) -> None:
    """src_root の DEPLOY_FILES の一覧を dst に平らに写す（読むだけ）。"""
    d = src_root / "device" / "unoq"
    names = [
        ln.strip()
        for ln in (d / "DEPLOY_FILES").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dst.mkdir()
    for n in names:
        shutil.copyfile(d / n, dst / n)


def child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


DRIVER = r"""
import hashlib, json, sys
d = sys.argv[1]
sys.path.insert(0, d)
import numpy as np
import led_rule as lr, m4_infer as mi, postprocess as pp

res = {}

def h(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()

def fx(a):
    return [float(v).hex() for v in np.asarray(a, dtype=np.float64).ravel()]

def err(f):
    try:
        f()
        return "ok"
    except Exception as e:
        return type(e).__name__ + ": " + str(e)

rng = np.random.default_rng(64)
N = 3000
prob = rng.random(N)
valid = rng.random(N) > 0.05
t = 0.25 * np.arange(N)
CFGS = [(0.85, 0.65, None, 0.5), (0.7, 0.4, 1.5, 0.5), (0.6, 0.5, 2.5, None),
        (0.5, 0.5, None, None), (0.9, 0.3, 2.0, 0.5)]
for i, (e, x, c, r) in enumerate(CFGS):
    st = pp.PostStepper(e, x, c, r)
    res[f"stepper{i}"] = h([bool(st.step(prob[k], valid[k], t[k])) for k in range(N)])
    res[f"post_mask{i}"] = h(pp.post_mask(prob, valid, t, e, x, c, r).tolist())
    res[f"cap_n{i}"] = st.cap_n
res["hysteresis"] = h(pp.hysteresis(prob, valid, 0.7, 0.4, t).tolist())
res["threshold"] = h(pp.threshold(prob, valid, 0.5).tolist())
res["ensemble"] = h(fx(pp.ensemble_mean([prob, prob[::-1], prob ** 2])))

def step_grid():
    s = pp.PostStepper(0.85, 0.65)
    s.step(0.9, True, 0.0)
    s.step(0.9, True, 0.3)

res["err_mask_grid"] = err(lambda: pp.post_mask(prob[:3], valid[:3], [0, 0.25, 0.6], 0.85, 0.65))
res["err_step_grid"] = err(step_grid)
res["err_cap"] = err(lambda: pp.PostStepper(0.85, 0.65, cap_s=0.3))
res["err_ref"] = err(lambda: pp.PostStepper(0.85, 0.65, refractory_s=0.4))
res["err_exit"] = err(lambda: pp.PostStepper(0.5, 0.6))
res["err_len"] = err(lambda: pp.post_mask(prob[:3], valid[:2], t[:3], 0.85, 0.65))
res["err_hyst_grid"] = err(lambda: pp.hysteresis(prob[:3], valid[:3], 0.7, 0.4, [0, 0.3, 0.5]))

pos = (rng.random(N) < 0.1).astype(int)
w = (250 * np.arange(N)).tolist()
st = lr.LedStepper()
res["led_stepper"] = h([st.step(a, int(b)) for a, b in zip(w, pos)])
res["led_states"] = h(lr.led_states(w, pos.tolist()))
res["led_err_order"] = err(lambda: lr.led_states([0, 0], [1, 1]))
res["led_err_len"] = err(lambda: lr.led_states([0, 250], [1]))
res["consts"] = [pp.HOP_S, mi.HOP_S, lr.GREEN_HOLD_MS, pp.GRID_TOL_S,
                 pp.REFRACTORY_S, list(pp.CAP_GRID_S)]

for name in ("m4-0038.npz", "m4-t4mm-4.npz"):
    model = mi.load_model(d + "/" + name)
    for feat in (False, True):
        r2 = np.random.default_rng(7)
        sig = r2.normal(0, 0.05, 16000 * 4).astype(np.float32)
        sig[20000:26000] += r2.normal(0, 0.5, 6000).astype(np.float32)
        det = mi.Detector(model, feat=feat)
        outs = []
        for k in range(13):
            seg = sig[4000 * k : 4000 * k + 16000]
            p, ps, led, f = det.step(seg, 250 * k)
            outs.append([float(p).hex(), ps, led, None if f is None else fx(f)])
        res[f"detector_{name}_{feat}"] = h(outs)
    probs = rng.random(2000)
    it = iter(probs)
    det = mi.Detector(model)
    det.features = lambda s: (None, None)
    det.prob = lambda M: float(next(it))
    outs = [list(det.step(None, 250 * k)[:3]) for k in range(2000)]
    res[f"detector_seq_{name}"] = h([[float(o[0]).hex(), o[1], o[2]] for o in outs])
    res[f"detector_seq_{name}_npos"] = sum(o[1] for o in outs) > 0
print(json.dumps(res, sort_keys=True))
"""


class MainCrossCheckAnalysis(unittest.TestCase):
    def test_default_path_matches_main(self):
        main = main_checkout()
        if main is None:
            self.skipTest(
                "main のチェックアウトが見つからない（ZM_MAIN_CHECKOUT で指す）か、"
                "このチェックアウト自身なので突き合わせない"
            )
        results = {}
        with tempfile.TemporaryDirectory() as tmp:
            for label, root in (("main", main), ("branch", ROOT)):
                dst = Path(tmp) / label
                copy_deploy(root, dst)
                r = subprocess.run(
                    [sys.executable, "-B", "-c", DRIVER, str(dst)],
                    capture_output=True,
                    text=True,
                    cwd=tmp,
                    env=child_env(),
                    timeout=600,
                )
                self.assertEqual(r.returncode, 0, f"{label}: {r.stderr[-2000:]}")
                results[label] = json.loads(r.stdout)
        a, b = results["main"], results["branch"]
        self.assertEqual(sorted(a), sorted(b))
        diff = sorted(k for k in a if a[k] != b[k])
        self.assertEqual(diff, [], "main と違う項目")
        # 列に陽性の窓が入っている（後処理の経路を通った）
        self.assertTrue(a["detector_seq_m4-t4mm-4.npz_npos"])


if __name__ == "__main__":
    unittest.main()
