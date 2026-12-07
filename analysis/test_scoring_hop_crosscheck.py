"""採点の関数の既定の引数での結果の突き合わせ（docs/decisions/0055 の 3「ステップ B では、
引数を足す採点の関数の既定の結果を、同じ形で 7009f19 と比べるテストを足す」、J1）。

ステップ B でキーワード専用のホップの引数を足した採点の関数（evaluate_detector._runs・
cough_linked・led_mismatch、m4_compare.fp_runs、m4_final_eval.load_detect・load_session・
agreement・run_length_s・breakdown）と evaluate.event_metrics を、既定の引数のまま、
取り込みの前のコミット REF_COMMIT（7009f19）の analysis と、このチェックアウトの analysis で、
別々の Python のプロセスで同じ合成の入力に当て、結果（float は float.hex）の JSON を比べる。

- 比べる相手: `git archive REF_COMMIT analysis` を一時ディレクトリに展開したもの（読むだけ）。
  git かコミットが無ければ skip する（test_trial_main_crosscheck.py と同じ流儀）。
- 入力は決まった種の乱数で作った合成の M4 の形のセッション（ホップ 250 ms）だけ。data/ は使わない。
  セッションのファイルは子のプロセスが一時ディレクトリに書く（両方の側で同じ中身）。
- このチェックアウトの側では、既定の値を明示して渡した呼び出し（hop_s=0.25 など）が既定と
  同じことも見る。

.venv/bin/python -B -m unittest discover -s analysis
"""

from __future__ import annotations
import json, subprocess, sys, tempfile, unittest
from pathlib import Path

from test_trial_main_crosscheck import REF_COMMIT, ROOT, SKIP_MSG, child_env


def extract_analysis(dst: Path) -> Path | None:
    """REF_COMMIT の analysis を dst に展開（読むだけ）。取り出せなければ None。"""
    import io, tarfile

    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "archive", "--format=tar", REF_COMMIT, "analysis"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    dst.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
        tf.extractall(dst, filter="data")
    a = dst / "analysis"
    if not (a / "m4_final_eval.py").is_file():
        return None
    return a


DRIVER = r"""
import json, sys
from pathlib import Path
src, work, explicit = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "1"
sys.path.insert(0, src)
import numpy as np
import evaluate, fixed_eval, led_rule, m4_infer, postprocess
import evaluate_detector as ed, m4_compare as mc, m4_final_eval as mfe

def fx(v):
    return float(v).hex()

def err(f):
    try:
        f()
        return "ok"
    except Exception as e:
        return type(e).__name__ + ": " + str(e)

rng = np.random.default_rng(55)
N = 1600
cfg = m4_infer.parse_config(fixed_eval.M4_CONFIG)
prob = rng.random(N) ** 3
# ところどころ高い塊
for a in rng.integers(20, N - 20, 40):
    prob[a : a + rng.integers(2, 9)] = 0.95
st = postprocess.PostStepper(cfg["enter"], cfg["exit"], cfg["cap_s"], cfg["refractory_s"])
led = led_rule.LedStepper()
rows = []
for k, p in enumerate(prob):
    w = 1000 + 250 * k
    pos = int(st.step(p, True, k * 0.25))
    lv = led.step(w, pos)
    if k % 97 == 5:
        pos = 1 - pos  # 装置との不一致を少し入れる
    if k % 131 == 7:
        lv = 3 - lv
    rows.append([str(w + 1020), str(w), str(pos), f"{p:.9g}", str(lv)])
t_end = 1000 + 250 * (N - 1) + 1000
o_start = 3000
ev = [(o_start, "o", "start"), (o_start + 50, "o", "conv")]
for t in sorted(rng.choice(np.arange(5000, t_end - 3000, 250), 60, replace=False).tolist()):
    ev.append((int(t) + int(rng.integers(0, 250)), "s", ""))
for lb in ("c", "t", "n"):
    for t in rng.choice(np.arange(5000, t_end - 3000, 250), 15, replace=False).tolist():
        ev.append((int(t), lb, ""))
ev.sort(key=lambda e: e[0])
d = work / "20261020-100000_self_meal"
d.mkdir(parents=True)
def wcsv(p, head, rr):
    p.write_text("\n".join([",".join(head)] + [",".join(r) for r in rr]) + "\n", encoding="utf-8")
wcsv(d / "events.csv", ["t_ms", "label", "note"], [[str(t), lb, nt] for t, lb, nt in ev])
wcsv(d / "detect.csv", ["t_ms", "window_t_ms", "positive", "prob", "led"], rows)
wcsv(d / "feat.csv", ["t_ms", "window_t_ms"] + [f"f{i}" for i in range(82)],
     [[r[0], r[1]] + ["0.5"] * 82 for i, r in enumerate(rows) if i % 53 != 3])
meta = {"subject": "self", "cond": "meal"}

res = {}
kw_hop_s = {"hop_s": 0.25} if explicit else {}
kw_hop_ms = {"hop_ms": 250} if explicit else {}
det = mfe.load_detect(d, **kw_hop_ms)
res["load_detect"] = [[r.t_ms, r.window_t_ms, r.positive, fx(r.prob), r.led] for r in det]
evs = mfe.load_events(d)
L = mfe.load_session(d, meta, evs, **kw_hop_ms)
sc, full = L.scored, L.full
res["load_session"] = [len(full.rows), len(sc.rows), fx(sc.t0_s), fx(sc.duration_s), fx(full.t0_s),
                       fx(full.duration_s), full.feat_missing, L.n_before, L.o_start_ms,
                       [fx(x) for x in sc.coughs], sorted((k, [fx(x) for x in v]) for k, v in L.info.markers.items())]
pos = sc.positive_windows()
res["runs"] = [[fx(x) for x in r] for r in ed._runs(pos, **kw_hop_s)]
res["fp_runs"] = [[fx(x) for x in r] for r in mc.fp_runs(sc.swallows, pos, **kw_hop_s)]
res["cough_linked"] = ed.cough_linked(sc, **kw_hop_s)
res["led_mismatch"] = sorted(ed.led_mismatch(full, **({"hold_ms": 1750} if explicit else {})).items())
res["run_length_s"] = [fx(mfe.run_length_s(r, **kw_hop_s)) for r in ed._runs(pos)]
m = evaluate.event_metrics(sc.swallows, pos, sc.duration_s, sc.t0_s)
res["event_metrics"] = {k: (fx(v) if isinstance(v, float) else v) for k, v in m.items()}
always = evaluate.event_metrics(sc.swallows, sc.all_windows(), sc.duration_s, sc.t0_s)
res["event_metrics_always"] = {k: (fx(v) if isinstance(v, float) else v) for k, v in always.items()}
ag_kw = dict(hop_s=0.25, mean_n=1, led_hold_ms=1750) if explicit else {}
res["agreement"] = mfe.agreement(full, cfg, **ag_kw)
bd = mfe.breakdown(sc, L.info, m, **kw_hop_s)
res["breakdown"] = {k: ([fx(x) for x in v] if k.startswith("len_") else v) for k, v in bd.items()}
# 止まり方（窓の差）
rows2 = [list(r) for r in rows]
del rows2[100]
d2 = work / "gap"
d2.mkdir()
wcsv(d2 / "detect.csv", ["t_ms", "window_t_ms", "positive", "prob", "led"], rows2)
res["load_detect_gap"] = err(lambda: mfe.load_detect(d2, **kw_hop_ms))
res["npos"] = len(pos)
res["nfp"] = len(res["fp_runs"])
print(json.dumps(res, sort_keys=True))
"""


class ScoringDefaultsMatchRef(unittest.TestCase):
    def run_driver(self, src: Path, work: Path, explicit: bool) -> dict:
        work.mkdir(parents=True)
        r = subprocess.run(
            [sys.executable, "-B", "-c", DRIVER, str(src), str(work), "1" if explicit else "0"],
            capture_output=True,
            text=True,
            cwd=work,
            env=child_env(),
            timeout=600,
        )
        self.assertEqual(r.returncode, 0, f"{src}: {r.stderr[-2000:]}")
        return json.loads(r.stdout)

    def test_defaults_match_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ref = extract_analysis(tmp / "src-ref")
            if ref is None:
                self.skipTest(SKIP_MSG)
            a = self.run_driver(ref, tmp / "w-ref", False)
            b = self.run_driver(ROOT / "analysis", tmp / "w-head", False)
            c = self.run_driver(ROOT / "analysis", tmp / "w-head-explicit", True)
        self.assertEqual(sorted(a), sorted(b))
        diff = sorted(k for k in a if a[k] != b[k])
        self.assertEqual(diff, [], f"{REF_COMMIT} と違う項目（既定の引数）")
        diff = sorted(k for k in b if b[k] != c[k])
        self.assertEqual(diff, [], "既定の値を明示した呼び出しと違う項目")
        # 合成の入力が経路を通った（陽性・誤検出・装置との不一致・led の不一致がある）
        self.assertGreater(a["npos"], 0)
        self.assertGreater(a["nfp"], 0)
        self.assertGreater(a["agreement"]["dev1_pc0"] + a["agreement"]["dev0_pc1"], 0)
        self.assertTrue(a["led_mismatch"])
        self.assertGreater(a["cough_linked"]["fp_runs"], 0)
        self.assertIn("250 ms ではない", a["load_detect_gap"])


if __name__ == "__main__":
    unittest.main()
