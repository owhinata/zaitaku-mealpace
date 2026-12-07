"""既定の経路の突き合わせ（J1「既定の経路は 1 ビットも変えない」、plan #63 の 5 節 9、
docs/decisions/0055。もとは #64 の I3）: このチェックアウトの postprocess・led_rule・m4_infer の
既定の経路と、detector.py の既定の起動（--trial・--variant なし）が、取り込みの前のコミット
REF_COMMIT（7009f19）と同じ結果を出すことを、別々の Python のプロセスで確かめる。

- 比べる相手: `git archive REF_COMMIT analysis device/unoq tools` を一時ディレクトリに展開した
  もの（main への取り込みの後は main のチェックアウトと自分を比べることになるため）。git か
  コミットが無ければ skip する。
- 配る一覧（device/unoq/DEPLOY_FILES。リンクは analysis/ の中身）を、どちらの側も一時
  ディレクトリに平らに写し、そこで -B と PYTHONDONTWRITEBYTECODE=1 で動かす（1 つの
  プロセスで両方を混ぜない）。
- 入力は決まった種の乱数と合成の PCM・合成の重みだけ。data/ は使わない。
- 後処理（MainCrossCheckAnalysis）: 各項目の結果（float は float.hex）の JSON の sha256 と、
  例外の文と定数。値そのものは表示しない。
- detector.py（MainCrossCheckDetector）: 再生（--replay --no-rpc、--feat あり・なし、
  重みは M4・R63・合成）・再生（RPC あり、偽の McuLink）・断る起動・--help と、ライブ
  （偽の arecord と偽の McuLink。単独モード、記録の経路（ハートビートあり）の --feat・
  --no-rpc の組）。標準出力の行・標準エラー・終了コード・RPC で送る値の列を比べる。
  伏せる（比べない）のは、どの版でも実行のたびに変わる値と、コードが違えば必ず違う値だけ:
  H の code_sha256（と標準エラーの単独モードの行の先頭 12 桁）、D の t_ms、T の proc_us・
  lat_us・queue・backlog、E の anchor_spread_ms・clock_drift_min_ms・clock_drift_max_ms・
  queue_max・cpu_s・子の cpu・wall_s、ライブだけ D・T・F の window_t_ms（anchor が到着の
  時刻で決まる）。行の数・種類・順、H・E の鍵の並びはそのまま比べる。

.venv/bin/python -B -m unittest discover -s analysis
"""

from __future__ import annotations
import json, os, re, shutil, subprocess, sys, tarfile, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REF_COMMIT = "7009f19"  # trial/hop-100ms の分かれた点（取り込みの前の main）
SKIP_MSG = (
    f"取り込みの前のコミット {REF_COMMIT} を git archive で取り出せない"
    "（git が無いか、コミットが無い）ので突き合わせない"
)


def extract_ref(dst: Path) -> Path | None:
    """REF_COMMIT の analysis・device/unoq・tools を dst に展開（読むだけ）。
    取り出せなければ None。"""
    try:
        r = subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "archive",
                "--format=tar",
                REF_COMMIT,
                "analysis",
                "device/unoq",
                "tools",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    import io

    dst.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
        tf.extractall(dst, filter="data")
    if not (dst / "device" / "unoq" / "DEPLOY_FILES").is_file():
        return None
    return dst


def copy_deploy(src_root: Path, dst: Path, syn: Path | None = None) -> None:
    """src_root の DEPLOY_FILES の一覧を dst に平らに写す（読むだけ）。syn があれば
    m4-0038.npz をその合成の重みに置き換える。"""
    d = src_root / "device" / "unoq"
    names = [
        ln.strip()
        for ln in (d / "DEPLOY_FILES").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dst.mkdir(parents=True)
    for n in names:
        shutil.copyfile(d / n, dst / n)
    if syn is not None:
        shutil.copyfile(syn, dst / "m4-0038.npz")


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
    def test_default_path_matches_ref(self):
        results = {}
        with tempfile.TemporaryDirectory() as tmp:
            ref = extract_ref(Path(tmp) / "src-ref")
            if ref is None:
                self.skipTest(SKIP_MSG)
            for label, root in (("ref", ref), ("head", ROOT)):
                dst = Path(tmp) / label / "dev"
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
        a, b = results["ref"], results["head"]
        self.assertEqual(sorted(a), sorted(b))
        diff = sorted(k for k in a if a[k] != b[k])
        self.assertEqual(diff, [], f"{REF_COMMIT} と違う項目")
        # 列に陽性の窓が入っている（後処理の経路を通った）
        self.assertTrue(a["detector_seq_m4-t4mm-4.npz_npos"])


# --- detector.py の既定の起動 ---

# 合成の PCM と合成の重みを作る（このチェックアウトの device/unoq/test_detector.py の
# 関数。両方の側に同じファイルを渡す）
PREP = r"""
import sys
dev, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, dev)
import numpy as np
import m4_infer, test_detector as td
wav = td.synth_pcm()[: 48000 * 20]
open(out + "/pcm.raw", "wb").write(wav.tobytes())
open(out + "/burst.raw", "wb").write(wav[48000 * 8 : 48000 * 13].tobytes())
with open(out + "/syn.npz", "wb") as f:
    np.savez(f, **td.synthetic_arrays(wav))
import json
t4 = m4_infer.load_model(dev + "/m4-t4mm-4.npz")
print(json.dumps({
    "cfg": td.CFG, "m4_sha": td.M4_SHA,
    "syn_sha": m4_infer.sha256_file(out + "/syn.npz"),
    "t4_cfg": str(t4["config"]), "t4_sha": m4_infer.sha256_file(dev + "/m4-t4mm-4.npz"),
}))
"""

# 1 つの版の detector.py を、同じプロセスで順に起動する（偽の McuLink・偽の arecord）
DET_DRIVER = r"""
import contextlib, io, json, os, sys, threading
(dev, cases_path, swaps, core, block) = sys.argv[1:6]
sys.path.insert(0, dev)
import audio_in
audio_in.SWAPS_PATH, audio_in.CORE_PATTERN_PATH, audio_in.SYS_BLOCK = swaps, core, block
import detector

FAKE_SRC = (
    "import sys, time\n"
    "data = sys.stdin.buffer.read()\n"
    "o = sys.stdout.buffer\n"
    "for i in range(0, len(data), 24000):\n"
    "    o.write(data[i:i+24000]); o.flush(); time.sleep(0.002)\n"
)

class FakeLink:
    def __init__(self, log):
        self.log = log
    def set_state(self, s):
        self.log.append(s)
    def close(self):
        self.log.append("close")

def pipe_writer(data, beats=False):
    r, w = os.pipe()
    done = threading.Event()
    def go():
        try:
            if beats:
                while not done.is_set():
                    os.write(w, b"\n")
                    done.wait(0.5)
            else:
                view = memoryview(data)
                while view:
                    view = view[os.write(w, view[:65536]):]
        except OSError:
            pass
        finally:
            os.close(w)
    th = threading.Thread(target=go, daemon=True)
    th.start()
    return r, th, done

res = {}
for c in json.load(open(cases_path)):
    log, out, err = [], io.StringIO(), io.StringIO()
    model = c["model"] and dev + "/" + c["model"]
    kind = c["kind"]
    if kind == "replay":
        fd, th, done = pipe_writer(open(c["pcm"], "rb").read())
    elif kind == "standalone":
        fd = os.open(os.devnull, os.O_RDONLY)
    elif kind == "record":
        fd, th, done = pipe_writer(b"", beats=True)
    else:
        fd = os.open(os.devnull, os.O_RDONLY)
    fake = None
    if kind in ("standalone", "record"):
        fake = ["sh", "-c", f'exec "{sys.executable}" -I -c "$0" "$@" < "{c["pcm"]}"', FAKE_SRC]
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        try:
            rc = detector.main(c["argv"], open_link=lambda: FakeLink(log),
                               live_argv=fake, stdin_fd=fd, stdout=out,
                               model_path=model)
        except SystemExit as e:
            rc = ("exit", e.code)
    if kind == "record":
        done.set()
    os.close(fd)
    if kind in ("replay", "record"):
        th.join(30)
    res[c["name"]] = {"rc": rc, "stdout": out.getvalue().splitlines(),
                      "stderr": err.getvalue().splitlines(), "rpc": log}
print(json.dumps(res, ensure_ascii=False))
"""

E_TIME_KEYS = (
    "anchor_spread_ms",
    "clock_drift_min_ms",
    "clock_drift_max_ms",
    "queue_max",
    "cpu_s",
    "wall_s",
)


def norm_run(r: dict, live: bool) -> dict:
    """伏せる値（モジュールの説明のとおり）を <t>・<code> に置き換えた写し。"""
    out = []
    for ln in r["stdout"]:
        k, _, rest = ln.partition(" ")
        if k in ("H", "E"):
            obj = json.loads(rest)
            if k == "H" and "code_sha256" in obj:
                obj["code_sha256"] = "<code>"
            if k == "E":
                for x in obj:
                    if x in E_TIME_KEYS or x.endswith("_cpu_s"):  # 子の cpu
                        obj[x] = "<t>"
            ln = f"{k} " + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        elif k in ("D", "T", "F"):
            f = rest.split(" ")
            if live:
                f[0] = "<w>"
            if k == "D":
                f[1] = "<t>"
            if k == "T":
                f[1:] = ["<t>"] * (len(f) - 1)
            ln = f"{k} " + " ".join(f)
        out.append(ln)
    err = [
        re.sub(r"(先頭 12 桁 )[0-9a-f]{12}", r"\1<code>", ln) for ln in r["stderr"]
    ]
    return {"rc": r["rc"], "stdout": out, "stderr": err, "rpc": r["rpc"]}


class MainCrossCheckDetector(unittest.TestCase):
    """--trial・--variant の無い detector.py が REF_COMMIT と同じ（J1）。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        ref = extract_ref(t / "src-ref")
        if ref is None:
            cls.tmp.cleanup()
            raise unittest.SkipTest(SKIP_MSG)
        cls.work = t / "work"
        cls.work.mkdir()
        r = subprocess.run(
            [sys.executable, "-B", "-c", PREP, str(ROOT / "device" / "unoq"), str(cls.work)],
            capture_output=True,
            text=True,
            cwd=cls.work,
            env=child_env(),
            timeout=600,
        )
        if r.returncode != 0:
            cls.tmp.cleanup()
            raise AssertionError(f"合成の入力を作れない: {r.stderr[-2000:]}")
        cls.k = json.loads(r.stdout)
        cls.dirs = {}
        for label, root in (("ref", ref), ("head", ROOT)):
            copy_deploy(root, t / label / "dev")
            copy_deploy(root, t / label / "syn", syn=cls.work / "syn.npz")
            cls.dirs[label] = (t / label / "dev", t / label / "syn")
        # 検出器の守り（スワップ・core_pattern）に見せる写し
        cls.swaps = t / "swaps"
        cls.swaps.write_text(
            "Filename\tType\tSize\tUsed\tPriority\n/dev/zram0 partition 100 0 100\n"
        )
        cls.core = t / "core_pattern"
        cls.core.write_text("core\n")
        cls.block = t / "block"
        (cls.block / "zram0").mkdir(parents=True)
        (cls.block / "zram0" / "backing_dev").write_text("none\n")
        cls.results = {}
        for label in ("ref", "head"):
            cls.results[label] = cls.run_all(label)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def cases(cls):
        k, w = cls.k, cls.work
        pcm, burst = str(w / "pcm.raw"), str(w / "burst.raw")
        m4 = ["--expect-config", k["cfg"], "--expect-sha256", k["m4_sha"]]
        syn = ["--expect-config", k["cfg"], "--expect-sha256", k["syn_sha"]]
        t4 = [
            "--model",
            "m4-t4mm-4.npz",
            "--expect-config",
            k["t4_cfg"],
            "--expect-sha256",
            k["t4_sha"],
        ]
        dev = [
            # 再生（--replay --no-rpc）
            ("replay_m4", "replay", ["--replay", "--no-rpc"] + m4, pcm),
            ("replay_m4_feat", "replay", ["--replay", "--no-rpc", "--feat"] + m4, pcm),
            ("replay_t4", "replay", ["--replay", "--no-rpc"] + t4, pcm),
            ("replay_t4_feat", "replay", ["--replay", "--no-rpc", "--feat"] + t4, pcm),
            # 断る起動・照合の不一致・--help・照合だけ
            ("refuse_standalone_replay", "none", ["--replay", "--standalone"] + m4, None),
            ("refuse_standalone_feat", "none", ["--live", "--standalone", "--feat"] + m4, None),
            ("refuse_model", "none", ["--replay", "--model", "x.npz"] + m4, None),
            ("refuse_device", "none", ["--replay", "--no-rpc", "--device", "hw:0"] + m4, None),
            ("refuse_unknown", "none", ["--replay", "--hop", "100"] + m4, None),
            (
                "mismatch",
                "none",
                ["--selftest", "--expect-config", k["cfg"], "--expect-sha256", "0" * 64],
                None,
            ),
            ("selftest", "none", ["--selftest"] + m4, None),
            ("help", "none", ["--help"], None),
        ]
        syn_cases = [
            ("syn_replay", "replay", ["--replay", "--no-rpc"] + syn, pcm),
            ("syn_replay_feat", "replay", ["--replay", "--no-rpc", "--feat"] + syn, pcm),
            ("syn_replay_rpc", "replay", ["--replay"] + syn, burst),
            ("syn_standalone", "standalone", ["--live", "--standalone"] + syn, burst),
            ("syn_record", "record", ["--live"] + syn, burst),
            ("syn_record_feat", "record", ["--live", "--feat"] + syn, burst),
            ("syn_record_norpc_feat", "record", ["--live", "--no-rpc", "--feat"] + syn, burst),
        ]
        return dev, syn_cases

    @classmethod
    def run_all(cls, label):
        res = {}
        for which, cases in zip((0, 1), cls.cases()):
            d = cls.dirs[label][which]
            spec = [
                {"name": n, "kind": kd, "argv": argv, "pcm": p, "model": None}
                for n, kd, argv, p in cases
            ]
            path = cls.work / f"cases-{label}-{which}.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            r = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    DET_DRIVER,
                    str(d),
                    str(path),
                    str(cls.swaps),
                    str(cls.core),
                    str(cls.block),
                ],
                capture_output=True,
                text=True,
                cwd=cls.work,
                env=child_env(),
                timeout=900,
            )
            if r.returncode != 0:
                raise AssertionError(f"{label}: {r.stderr[-2000:]}")
            res.update(json.loads(r.stdout))
        return res

    def kinds(self):
        dev, syn = self.cases()
        return {n: kd for n, kd, _, _ in dev + syn}

    def test_d1_every_case_matches_ref(self):
        a, b = self.results["ref"], self.results["head"]
        self.assertEqual(sorted(a), sorted(b))
        for name, kind in self.kinds().items():
            with self.subTest(case=name):
                live = kind in ("standalone", "record")
                na = norm_run(a[name], live)
                nb = norm_run(b[name], live)
                self.assertEqual(na["rc"], nb["rc"])
                self.assertEqual(na["stderr"], nb["stderr"])
                self.assertEqual(na["rpc"], nb["rpc"])
                self.assertEqual(len(na["stdout"]), len(nb["stdout"]))
                bad = [
                    i for i, (x, y) in enumerate(zip(na["stdout"], nb["stdout"])) if x != y
                ]
                self.assertEqual(bad[:5], [], f"{REF_COMMIT} と違う行（先頭 5 つの番号）")

    def test_d2_cases_exercise_the_paths(self):
        # 比べた列が空でない・陽性と顔（2）を含む・止まり方が想定どおり
        a = self.results["ref"]
        for n in ("replay_m4", "replay_m4_feat", "replay_t4", "replay_t4_feat"):
            self.assertEqual(a[n]["rc"], 0, a[n]["stderr"][-3:])
            self.assertGreater(sum(ln.startswith("D ") for ln in a[n]["stdout"]), 70)
        self.assertTrue(any(ln.startswith("F ") for ln in a["replay_m4_feat"]["stdout"]))
        for n in ("syn_replay", "syn_replay_feat"):
            d = [ln.split() for ln in a[n]["stdout"] if ln.startswith("D ")]
            self.assertIn("1", [x[4] for x in d])
            self.assertIn("2", [x[5] for x in d])
        for n in ("refuse_standalone_replay", "refuse_standalone_feat", "refuse_model",
                  "refuse_device", "refuse_unknown"):
            self.assertEqual(a[n]["rc"], ["exit", 2], n)
            self.assertTrue(a[n]["stderr"], n)
        self.assertEqual(a["mismatch"]["rc"], 2)
        self.assertEqual(a["selftest"]["rc"], 0)
        self.assertEqual(a["help"]["rc"], ["exit", 0])
        self.assertIn(2, a["syn_replay_rpc"]["rpc"])
        self.assertGreater(len(a["syn_standalone"]["rpc"]), 10)
        self.assertEqual(a["syn_standalone"]["stdout"], [])
        for n in ("syn_record", "syn_record_feat", "syn_record_norpc_feat"):
            d = [ln for ln in a[n]["stdout"] if ln.startswith("D ")]
            self.assertGreater(len(d), 10, n)
        self.assertTrue(any(ln.startswith("F ") for ln in a["syn_record_feat"]["stdout"]))
        self.assertEqual(a["syn_record_norpc_feat"]["rpc"], [])


if __name__ == "__main__":
    unittest.main()
