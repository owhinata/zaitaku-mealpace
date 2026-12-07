"""detector.py の試し（--trial、Issue #64、plan #64 の 5 節 1、docs/decisions/0054）と、
--trial の無い経路が main と同じこと（I3）のテスト。PC で合成だけ（data/ を使わない。
記録の音声を使わない）。

- I3 の突き合わせ: main のチェックアウト（環境変数 ZM_MAIN_CHECKOUT。無ければこの
  ワークツリーの git の共通ディレクトリの親）とこのブランチの配る一覧を、それぞれ
  一時ディレクトリに写し（main には書かない）、別々のプロセスで同じ合成の入力を
  流して比べる。
  - 再生（--replay --no-rpc）: 行の種類と順、終了コード、H 行（code_sha256 を除く）、
    D 行の window_t_ms・prob・positive・led、T 行の window_t_ms、F 行、E 行の窓の数・
    止まり方・rpc・overrun_lines・rpc_errors・鍵の並び、標準エラーの文（数字と
    code_sha256 の 16 進を伏せた並び）。実行のたびに変わる値（D の t_ms、T の
    proc_us・lat_us・queue・backlog、E の時計の診断値・queue_max・cpu・所要時間）は
    比べない。
  - RPC（偽の McuLink）: 再生（RPC あり）、単独モード、記録の経路（ハートビート
    あり）の、送る値と回数の列と終了コード。
- 試し: --trial の受け付け、Pipeline の格子（hop16 = 1600）、再生の出力と
  tools/trial_hop.recompute（PC の再計算）の一致、H 行、集計の行（集計だけで、
  確率の文字列が入らない。静的な検査も）。

.venv/bin/python -B -m unittest discover -s device/unoq
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

import audio_in
import detector
import m4_infer
import test_detector as td  # 合成の PCM・合成の重み・偽の McuLink（関数と定数だけ）

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for _p in (ROOT / "tools", ROOT / "analysis"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
import record  # noqa: E402
import trial_hop  # noqa: E402
import unoq_replay_check as urc  # noqa: E402

CFG, M4_SHA = td.CFG, td.M4_SHA
T4MM = "m4-t4mm-4.npz"

# 検出器の守り（スワップ・core_pattern）に見せる写し（このモジュールの分）
_TMP = tempfile.TemporaryDirectory()
SWAPS = pathlib.Path(_TMP.name) / "swaps"
SWAPS.write_text(
    "Filename\tType\tSize\tUsed\tPriority\n/dev/zram0 partition 100 0 100\n"
)
CORE = pathlib.Path(_TMP.name) / "core_pattern"
CORE.write_text("core\n")
BLOCK = pathlib.Path(_TMP.name) / "block"
(BLOCK / "zram0").mkdir(parents=True)
(BLOCK / "zram0" / "backing_dev").write_text("none\n")
_REAL = (audio_in.SWAPS_PATH, audio_in.CORE_PATTERN_PATH, audio_in.SYS_BLOCK)


def setUpModule():
    audio_in.SWAPS_PATH = str(SWAPS)
    audio_in.CORE_PATTERN_PATH = str(CORE)
    audio_in.SYS_BLOCK = str(BLOCK)


def tearDownModule():
    audio_in.SWAPS_PATH, audio_in.CORE_PATTERN_PATH, audio_in.SYS_BLOCK = _REAL
    if _FIX is not None:
        _FIX["tmp"].cleanup()
    _TMP.cleanup()


def r63():
    fixed_eval, _, _ = record.analysis_modules()
    return fixed_eval.R63_CONFIG, record.m4_model_fields(fixed_eval.R63_MODEL)[
        "sha256"
    ]


_FIX = None


def fixture():
    """合成の PCM（20 秒）・合成の重み・このブランチの配る一覧の写し。"""
    global _FIX
    if _FIX is None:
        tmp = tempfile.TemporaryDirectory()
        wav = td.synth_pcm()[: 48000 * 20]  # 振幅の大きい区間 10〜12 秒を含む
        arrays = td.synthetic_arrays(wav)
        syn = pathlib.Path(tmp.name) / "syn.npz"
        with open(syn, "wb") as f:
            np.savez(f, **arrays)
        _FIX = {
            "tmp": tmp,
            "wav": wav,
            "pcm": wav.tobytes(),
            "arrays": arrays,
            "syn": syn,
            "syn_sha": m4_infer.sha256_file(syn),
            "syn_model": m4_infer.load_model(syn),
        }
    return _FIX


@contextlib.contextmanager
def syn_trial_constants():
    """テストの間だけ、試しの期待の構成・sha256 を合成の重み（陽性が出るように
    作ったもの）の値に差し替える（装置の値は TrialGuardTest で確かめる）。"""
    f = fixture()
    with mock.patch.object(detector, "TRIAL_CONFIG", CFG), mock.patch.object(
        detector, "TRIAL_SHA256", f["syn_sha"]
    ):
        yield


def burst_pcm(seconds):
    """合成の PCM の 8 秒目から seconds 秒（振幅の大きい区間 10〜12 秒を含む。
    合成の重みで陽性と顔 2 が出る）。"""
    f = fixture()
    return f["pcm"][48000 * 4 * 8 : 48000 * 4 * (8 + seconds)]


# --- main のチェックアウトとの突き合わせ（I3） ---


def main_checkout():
    env = os.environ.get("ZM_MAIN_CHECKOUT")
    if env:
        p = pathlib.Path(env)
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
        p = pathlib.Path(r.stdout.strip()).parent
    if not (p / "device" / "unoq" / "DEPLOY_FILES").is_file():
        return None
    if p.resolve() == ROOT.resolve():
        return None
    return p


def copy_deploy(src_root, dst, syn=None):
    """src_root の配る一覧を dst に平らに写す（読むだけ）。syn があれば
    m4-0038.npz をその合成の重みに置き換える。"""
    d = pathlib.Path(src_root) / "device" / "unoq"
    names = [
        ln.strip()
        for ln in (d / "DEPLOY_FILES").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dst.mkdir()
    for n in names:
        shutil.copyfile(d / n, dst / n)
    if syn is not None:
        shutil.copyfile(syn, dst / "m4-0038.npz")


def child_env():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def run_wrapped(dev, args, pcm, cwd):
    r = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            td.WRAP,
            str(dev),
            str(SWAPS),
            str(CORE),
            str(BLOCK),
            *args,
        ],
        input=pcm,
        capture_output=True,
        cwd=cwd,
        env=child_env(),
        timeout=600,
    )
    return (
        r.returncode,
        r.stdout.decode("utf-8").splitlines(),
        r.stderr.decode("utf-8"),
    )


def norm_stderr(text):
    """数字と 16 進の code_sha256 の先頭を伏せた文の並び。"""
    out = []
    for ln in text.splitlines():
        ln = re.sub(r"[0-9a-f]{12,64}", "<hex>", ln)
        out.append(re.sub(r"\d", "#", ln))
    return out


def summarize(rc, lines, err):
    """比べる値（実行のたびに変わる値を除く）。"""
    s = {"rc": rc, "kinds": [ln[:1] for ln in lines], "stderr": norm_stderr(err)}
    D, T, F = [], [], []
    for ln in lines:
        k = ln[:1]
        if k == "H":
            h = json.loads(ln[2:])
            h.pop("code_sha256", None)
            s["H"] = h
        elif k == "E":
            e = json.loads(ln[2:])
            s["E_keys"] = list(e)
            s["E"] = {
                x: e[x]
                for x in ("windows", "stop", "rpc", "overrun_lines", "rpc_errors")
            }
        elif k == "D":
            f = ln.split()
            D.append([f[1], f[3], f[4], f[5]])
        elif k == "T":
            T.append(ln.split()[1])
        elif k == "F":
            F.append(ln)
    s["D"], s["T"], s["F"] = D, T, F
    return s


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


RPC_DRIVER = r"""
import contextlib, io, json, os, re, sys, threading, time
(dev, model, sha, cfg, pcm_path, swaps, core, block) = sys.argv[1:9]
sys.path.insert(0, dev)
import audio_in
audio_in.SWAPS_PATH, audio_in.CORE_PATTERN_PATH, audio_in.SYS_BLOCK = swaps, core, block
import detector, mcu_rpc

FAKE_SRC = (
    "import sys, time\n"
    "data = sys.stdin.buffer.read()\n"
    "o = sys.stdout.buffer\n"
    "for i in range(0, len(data), 24000):\n"
    "    o.write(data[i:i+24000]); o.flush(); time.sleep(0.002)\n"
    "if len(sys.argv) < 2:\n"
    "    time.sleep(30)\n"
)

class FakeLink:
    def __init__(self, log):
        self.log = log
    def set_state(self, s):
        self.log.append(s)
    def close(self):
        self.log.append("close")

pcm = open(pcm_path, "rb").read()
fake = ["sh", "-c", f'exec "{sys.executable}" -I -c "$0" "$@" < "{pcm_path}"', FAKE_SRC, "end"]
base = ["--expect-config", cfg, "--expect-sha256", sha]

def norm(t):
    return [re.sub(r"\d", "#", re.sub(r"[0-9a-f]{12,64}", "<hex>", ln)) for ln in t.splitlines()]

def run(argv, stdin_fd, live_argv=None):
    log, out, err = [], io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = detector.main(argv + base, open_link=lambda: FakeLink(log),
                           live_argv=live_argv, stdin_fd=stdin_fd, stdout=out,
                           model_path=model)
    n = sum(1 for ln in out.getvalue().splitlines() if ln.startswith("D "))
    return {"rc": rc, "log": log, "windows": n, "stderr": norm(err.getvalue())}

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
r, th, done = pipe_writer(pcm)
res["replay_rpc"] = run(["--replay"], r)
os.close(r); th.join(30)
null = os.open(os.devnull, os.O_RDONLY)
res["standalone"] = run(["--live", "--standalone"], null, fake)
os.close(null)
r, th, done = pipe_writer(b"", beats=True)
res["live_record_path"] = run(["--live"], r, fake)
done.set(); os.close(r); th.join(30)
print(json.dumps(res))
"""


class MainCrossCheckDetector(unittest.TestCase):
    """--trial の無い detector.py が main と同じ（I3）。"""

    @classmethod
    def setUpClass(cls):
        cls.main = main_checkout()
        if cls.main is None:
            raise unittest.SkipTest(
                "main のチェックアウトが見つからない（ZM_MAIN_CHECKOUT で指す）か、"
                "このチェックアウト自身なので突き合わせない"
            )
        cls.f = fixture()
        cls.tmp = tempfile.TemporaryDirectory()
        t = pathlib.Path(cls.tmp.name)
        cls.dirs = {}
        for label, root in (("main", cls.main), ("branch", ROOT)):
            copy_deploy(root, t / f"dev-{label}")
            copy_deploy(root, t / f"syn-{label}", syn=cls.f["syn"])
            cls.dirs[label] = (t / f"dev-{label}", t / f"syn-{label}")
        cls.work = t / "work"
        cls.work.mkdir()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def both(self, which, args, pcm):
        out = {}
        for label in ("main", "branch"):
            dev = self.dirs[label][0 if which == "dev" else 1]
            out[label] = summarize(*run_wrapped(dev, args, pcm, self.work))
        return out["main"], out["branch"]

    def assertSame(self, a, b):
        self.assertEqual(sorted(a), sorted(b))
        diff = sorted(k for k in a if digest(a[k]) != digest(b[k]))
        self.assertEqual(diff, [], "main と違う項目")

    def test_x1_replay_lines_match_main(self):
        cfg63, sha63 = r63()
        pcm = self.f["pcm"]
        syn_sha = self.f["syn_sha"]
        cases = (
            ("dev", ["--replay", "--no-rpc"], CFG, M4_SHA),
            ("dev", ["--replay", "--no-rpc", "--model", T4MM], cfg63, sha63),
            ("syn", ["--replay", "--no-rpc", "--feat"], CFG, syn_sha),
            ("syn", ["--replay", "--no-rpc"], CFG, syn_sha),
        )
        for which, args, cfg, sha in cases:
            with self.subTest(args=args, which=which):
                a, b = self.both(
                    which,
                    args + ["--expect-config", cfg, "--expect-sha256", sha],
                    pcm,
                )
                self.assertEqual(a["rc"], 0, a["stderr"][-3:])
                self.assertGreater(len(a["D"]), 0)
                self.assertSame(a, b)
                if which == "syn":
                    # 陽性と顔（2）を含む列で比べた
                    self.assertIn("1", [d[2] for d in a["D"]])
                    self.assertIn("2", [d[3] for d in a["D"]])

    def test_x2_refusals_match_main(self):
        cases = (
            ["--replay", "--standalone"],
            ["--selftest", "--standalone"],
            ["--live", "--standalone", "--feat"],
            ["--replay", "--model", "x.npz"],
            ["--replay", "--no-rpc", "--device", "hw:0"],
        )
        for args in cases:
            with self.subTest(args=args):
                a, b = self.both(
                    "dev",
                    args + ["--expect-config", CFG, "--expect-sha256", M4_SHA],
                    b"",
                )
                self.assertEqual(a["rc"], 2)
                self.assertSame(a, b)
        # 照合が通らない（2、H 行なし）も同じ文
        a, b = self.both(
            "dev",
            ["--selftest", "--expect-config", CFG, "--expect-sha256", "0" * 64],
            b"",
        )
        self.assertEqual(a["rc"], 2)
        self.assertSame(a, b)

    def test_x3_rpc_sequences_match_main(self):
        with tempfile.TemporaryDirectory() as d:
            pcm_path = pathlib.Path(d) / "pcm.raw"
            pcm_path.write_bytes(burst_pcm(5))  # 5 秒（合成）
            res = {}
            for label in ("main", "branch"):
                r = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        RPC_DRIVER,
                        str(self.dirs[label][0]),
                        str(self.f["syn"]),
                        self.f["syn_sha"],
                        CFG,
                        str(pcm_path),
                        str(SWAPS),
                        str(CORE),
                        str(BLOCK),
                    ],
                    capture_output=True,
                    text=True,
                    cwd=self.work,
                    env=child_env(),
                    timeout=600,
                )
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                res[label] = json.loads(r.stdout)
        a, b = res["main"], res["branch"]
        n = urc.device_windows(48000 * 5)
        self.assertEqual(a["replay_rpc"]["rc"], 0)
        self.assertEqual(len(a["replay_rpc"]["log"]), 1 + n + 2)
        self.assertEqual(a["standalone"]["windows"], 0)  # 行を出さない
        self.assertGreaterEqual(len(a["standalone"]["log"]), 1 + n + 2)
        self.assertGreater(a["live_record_path"]["windows"], 0)
        self.assertIn(2, a["replay_rpc"]["log"])
        self.assertSame(a, b)


# --- 試し（--trial） ---


class TrialArgsTest(unittest.TestCase):
    BASE = ["--expect-config", CFG, "--expect-sha256", M4_SHA]

    def parse(self, *args):
        return detector.parse_args(list(args) + self.BASE)

    def test_t1_accepts_only_two_forms(self):
        for v in detector.TRIAL_VARIANTS:
            a = self.parse("--live", "--standalone", "--trial", v, "--model", T4MM)
            self.assertEqual((a.trial, a.model), (v, T4MM))
            a = self.parse("--replay", "--no-rpc", "--trial", v, "--model", T4MM)
            self.assertEqual(a.trial, v)
        bad = (
            ["--live", "--trial", "h100m3", "--model", T4MM],
            ["--live", "--no-rpc", "--trial", "h100m3", "--model", T4MM],
            ["--live", "--standalone", "--feat", "--trial", "h100m3", "--model", T4MM],
            ["--replay", "--trial", "h100m3", "--model", T4MM],
            ["--replay", "--no-rpc", "--feat", "--trial", "h100m3", "--model", T4MM],
            ["--selftest", "--trial", "h100m3", "--model", T4MM],
            ["--live", "--standalone", "--trial", "h100m3"],
            ["--live", "--standalone", "--trial", "h100m3", "--model", "m4-0038.npz"],
            ["--replay", "--no-rpc", "--trial", "h100m3"],
            ["--live", "--standalone", "--trial", "h100", "--model", T4MM],
            ["--live", "--standalone", "--trial", "h250m2", "--model", T4MM],
        )
        for args in bad:
            with self.subTest(args=args):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        self.parse(*args)
                self.assertEqual(cm.exception.code, 2)
        self.assertIsNone(self.parse("--replay").trial)

    def test_t2_constants(self):
        self.assertEqual(
            detector.TRIAL_VARIANTS,
            {"h250": (250, 1), "h100m2": (100, 2), "h100m3": (100, 3)},
        )
        self.assertEqual(detector.TRIAL_VARIANTS, trial_hop.VARIANTS)
        self.assertEqual(detector.TRIAL_MODEL, T4MM)
        self.assertIn(T4MM, detector.MODEL_NAMES)
        self.assertEqual(detector.TRIAL_REPORT_S, 60)
        # 既定の値は変えない（I3）
        self.assertEqual((detector.HOP16, detector.HOP_MS), (4000, 250))
        self.assertEqual(detector.STALL_WINDOWS, 8)
        self.assertEqual(detector.IDLE_OFF_S, 1.0)
        for v in detector.TRIAL_VARIANTS:
            self.assertEqual(detector.trial_params(v), trial_hop.variant_params(v))
        self.assertEqual(detector.trial_params("h100m3")["led_hold_ms"], 1900)
        self.assertEqual(detector.trial_params("h250")["led_hold_ms"], 1750)
        # 使い方の文に --trial を出さない（--trial の無い起動の文を変えない）
        ap_help = io.StringIO()
        with contextlib.redirect_stdout(ap_help), self.assertRaises(SystemExit):
            detector.parse_args(["--help"])
        self.assertNotIn("--trial", ap_help.getvalue())


def feed_pipe(data):
    r, w = os.pipe()

    def run():
        try:
            td._write_all(w, data)
        except BrokenPipeError:
            pass
        finally:
            os.close(w)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return r, th


def run_replay_inproc(argv, pcm, model_path=None):
    r, th = feed_pipe(pcm)
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            rc = detector.main(
                argv, stdin_fd=r, stdout=out, model_path=model_path
            )
    finally:
        os.close(r)
        th.join(timeout=30)
    return rc, out.getvalue().splitlines(), err.getvalue()


class TrialReplayTest(unittest.TestCase):
    """--replay --no-rpc --trial の出力 = trial_hop.recompute（PC の再計算）。"""

    @classmethod
    def setUpClass(cls):
        cls.f = fixture()
        cls.wav = cls.f["wav"][: 48000 * 12]
        cls.pcm = cls.wav.tobytes()

    def replay(self, variant, model_path, cfg, sha):
        return run_replay_inproc(
            [
                "--replay",
                "--no-rpc",
                "--trial",
                variant,
                "--model",
                T4MM,
                "--expect-config",
                cfg,
                "--expect-sha256",
                sha,
            ],
            self.pcm,
            model_path,
        )

    def check(self, variant, model_path, cfg, sha, model, want_pos):
        rc, lines, err = self.replay(variant, model_path, cfg, sha)
        self.assertEqual(rc, 0, err)
        dev = urc.collect(lines)
        p = detector.trial_params(variant)
        self.assertEqual(dev["bad"], 0)
        self.assertEqual(dev["H"]["trial"], variant)
        self.assertEqual(dev["H"]["trial_mean_n"], p["mean_n"])
        self.assertEqual(dev["H"]["trial_led_hold_ms"], p["led_hold_ms"])
        self.assertEqual(dev["H"]["hop_ms"], p["hop_ms"])
        self.assertIsNone(
            trial_hop.trial_header_error(
                dict(dev["H"], code_sha256="x"),
                {
                    "m4_config": dev["H"]["m4_config"],
                    "model": {"sha256": dev["H"]["model_sha256"]},
                    "code_sha256": "x",
                },
                variant,
            )
        )
        pc = trial_hop.recompute(self.wav, model, variant)
        res = urc.compare(dev, pc, False)
        self.assertTrue(res["same_windows"])
        self.assertEqual(
            res["windows_device"],
            trial_hop.device_windows(len(self.wav), 16 * p["hop_ms"]),
        )
        self.assertLessEqual(res["prob_max_diff"], 1e-5)
        self.assertEqual(res["positive_mismatch"], 0)
        self.assertEqual(res["led_mismatch"], 0)
        self.assertTrue(res["ok"])
        self.assertEqual(dev["E"]["windows"], res["windows_device"])
        self.assertEqual(dev["E"]["stop"], "eof")
        w = [r[0] for r in dev["D"]]
        self.assertEqual(w, [p["hop_ms"] * k for k in range(len(w))])
        if want_pos:
            self.assertTrue(pc["positive"].any())
            self.assertIn(2, list(pc["led"]))
        self.assertIn("試し（#64、0054。評価ではない）", err)
        self.assertIn("試しの集計（全体、eof）", err)
        return dev, pc

    def test_t3_synthetic_weights_each_variant(self):
        f = self.f
        outs = {}
        for v in detector.TRIAL_VARIANTS:
            with self.subTest(variant=v), syn_trial_constants():
                outs[v] = self.check(
                    v, f["syn"], CFG, f["syn_sha"], f["syn_model"], True
                )
        # 平均で後処理の入力が変わる（h100m2 と h100m3 の positive の列が違う）
        self.assertNotEqual(
            list(outs["h100m2"][1]["positive"]),
            list(outs["h100m3"][1]["positive"]),
        )

    def test_t4_t4mm_weights_h100m3(self):
        cfg63, sha63 = r63()
        model = m4_infer.load_model(HERE / T4MM)
        self.check("h100m3", HERE / T4MM, cfg63, sha63, model, False)

    def test_t5_header_without_trial_is_unchanged(self):
        rc, lines, err = run_replay_inproc(
            [
                "--replay",
                "--no-rpc",
                "--expect-config",
                CFG,
                "--expect-sha256",
                M4_SHA,
            ],
            self.pcm[: 48000 * 4 * 3],
        )
        self.assertEqual(rc, 0, err)
        h = json.loads(lines[0][2:])
        self.assertNotIn("trial", h)
        self.assertEqual(h["hop_ms"], 250)
        self.assertNotIn("試し", err)
        w = [int(ln.split()[1]) for ln in lines if ln.startswith("D ")]
        self.assertEqual(w, [250 * k for k in range(len(w))])


class TrialPipelineTest(unittest.TestCase):
    """hop16 = 1600: 窓の境目が 16000 + 1600 k、window_t_ms が anchor + 100 k。"""

    def test_t6_grid_1600(self):
        clk = td.FakeClock()
        mono = td.FakeClock()
        out = td.PipelineTest.Out()

        class Det:
            def __init__(self):
                self.at = []

            def step(self, seg, w):
                self.at.append((p.n16, w))
                return 0.5, 0, 1, None

        det = Det()
        p = detector.Pipeline(
            det,
            out,
            lambda led: None,
            False,
            0,
            clock_ns=clk,
            mono_ns=mono,
            decim=td.PipelineTest.Decim(clk),
            hop16=1600,
            hop_ms=100,
        )
        for _ in range(20):
            p.feed(np.zeros(6000, np.float64).tobytes(), 0, clk.t)  # 2000 ずつ
        n16 = 20 * 2000
        n = (n16 - 16000) // 1600 + 1
        self.assertEqual(det.at, [(16000 + 1600 * k, 100 * k) for k in range(n)])
        T = [ln.split() for ln in out.lines if ln[0] == "T"]
        self.assertEqual([int(t[1]) for t in T], [100 * k for k in range(n)])
        # 1 ホップの入力処理 = 新しい 1600 サンプル = 4800 入力 × 10 ns
        self.assertEqual({int(t[2]) for t in T}, {48})

    def test_t7_stats_receive_only_aggregates(self):
        clk = td.FakeClock()
        out = td.PipelineTest.Out()
        got = []

        class Stats:
            def window(self, proc, lat, backlog):
                got.append(("w", proc, lat, backlog))

            def read_delay(self, ms):
                got.append(("d", ms))

        p = detector.Pipeline(
            td.PipelineTest.Det(clk, 1000),
            out,
            lambda led: None,
            True,
            0,
            clock_ns=clk,
            mono_ns=td.FakeClock(),
            decim=td.PipelineTest.Decim(clk),
            hop16=1600,
            hop_ms=100,
            stats=Stats(),
        )
        for _ in range(12):
            p.feed(np.zeros(6000, np.float64).tobytes(), 0, clk.t)
        ws = [g for g in got if g[0] == "w"]
        self.assertEqual(len(ws), (24000 - 16000) // 1600 + 1)
        self.assertTrue(any(g[0] == "d" for g in got))
        st = detector.TrialStats(100, 60, clock=lambda: 0.0)
        st.window(150e6, 160e6, 3)
        st.window(50e6, 60e6, 0)
        st.read_delay(12.5)
        line = st.part_line(0, 0)
        self.assertIn("ホップ 2", line)
        self.assertIn("ホップに収まらない 1", line)
        self.assertIn("backlog の最大 3 サンプル", line)
        self.assertIn("読みの遅れの最大 12.5 ms", line)
        end = st.end_line("signal", 1, 0, 3.0, 4.0)
        self.assertIn("試しの集計（全体、signal）", end)
        self.assertIn("cpu_s÷wall_s=0.75", end)
        self.assertIn("rpc_errors=1", end)


class TrialStandaloneTest(unittest.TestCase):
    """--live --standalone --trial（偽の arecord と偽の McuLink）。"""

    FAKE_SRC = td.StandaloneTest.FAKE_SRC

    @classmethod
    def setUpClass(cls):
        cls.f = fixture()

    def run_trial(self, variant, seconds=5, stop_after=3.0, sig=signal.SIGTERM):
        pcm = burst_pcm(seconds)
        with tempfile.TemporaryDirectory() as d:
            pcm_path = pathlib.Path(d) / "pcm.raw"
            pcm_path.write_bytes(pcm)
            fake = [
                "sh",
                "-c",
                f'exec "{sys.executable}" -I -c "$0" "$@" < "{pcm_path}"',
                self.FAKE_SRC,
            ]
            null = os.open(os.devnull, os.O_RDONLY)
            timer = threading.Timer(stop_after, os.kill, (os.getpid(), sig))
            log, out, err = [], io.StringIO(), io.StringIO()
            timer.start()
            try:
                with contextlib.redirect_stderr(err), mock.patch.object(
                    detector, "TRIAL_REPORT_S", 0.5
                ), syn_trial_constants():
                    rc = detector.main(
                        [
                            "--live",
                            "--standalone",
                            "--trial",
                            variant,
                            "--model",
                            T4MM,
                            "--expect-config",
                            CFG,
                            "--expect-sha256",
                            self.f["syn_sha"],
                        ],
                        open_link=lambda: td.FakeLink(log),
                        live_argv=fake,
                        stdin_fd=null,
                        stdout=out,
                        model_path=self.f["syn"],
                    )
            finally:
                timer.cancel()
                os.close(null)
        return rc, out.getvalue(), err.getvalue(), log

    def test_t8_stats_lines_and_no_probabilities(self):
        rc, out, err, log = self.run_trial("h100m3")
        self.assertEqual(rc, 0, err)
        self.assertEqual(out, "")
        self.assertIn("試し（#64、0054。評価ではない）: h100m3、ホップ 100 ms", err)
        self.assertIn("直近 3 窓の平均", err)
        self.assertIn("緑の保持 1900 ms", err)
        self.assertIn("試しの集計（直近 0.5 秒）", err)
        self.assertIn("試しの集計（全体、signal）", err)
        self.assertIn("cpu_s÷wall_s=", err)
        self.assertIn("終わり（signal）windows=", err)
        self.assertEqual(log[0], 0)
        self.assertEqual(log[-2:], [0, "close"])
        sent = [s for s in log if s in (1, 2)]
        n = trial_hop.device_windows(48000 * 5, 1600)
        self.assertEqual(len(sent), n)  # 窓ごとに 1 回（100 ms ごと）
        self.assertIn(2, sent)
        for ln in err.splitlines():
            with self.subTest(line=ln[:40]):
                self.assertTrue(ln.startswith("detector: "), ln)
                self.assertIsNone(re.match(r"[HFDTE] ", ln[10:]), ln)
        # 同じ入力の窓ごとの prob（再生、行あり）の文字列が標準エラーに無い
        with syn_trial_constants():
            rc2, lines, _ = self.replay_probs()
        self.assertEqual(rc2, 0)
        probs = [ln.split()[3] for ln in lines if ln.startswith("D ")]
        self.assertTrue(probs)
        for p in probs:
            if len(p) >= 6:
                self.assertNotIn(p, err)

    def replay_probs(self):
        return run_replay_inproc(
            [
                "--replay",
                "--no-rpc",
                "--trial",
                "h100m3",
                "--model",
                T4MM,
                "--expect-config",
                CFG,
                "--expect-sha256",
                self.f["syn_sha"],
            ],
            burst_pcm(5),
            self.f["syn"],
        )

    def test_t9_sigint_stops_with_signal(self):
        before = signal.getsignal(signal.SIGINT)
        rc, out, err, log = self.run_trial(
            "h250", seconds=3, stop_after=2.0, sig=signal.SIGINT
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("試しの集計（全体、signal）", err)
        self.assertEqual(log[-2:], [0, "close"])
        # 後始末の後は SIGINT の扱いを戻す
        self.assertIs(signal.getsignal(signal.SIGINT), before)


class TrialGuardTest(unittest.TestCase):
    """--trial の重みは R63 の構成・重みだけ（期待の値と、読み込んだファイル）。
    違えば入力を開く前に 2 で止まる（H 行なし、RPC を開かない、入力の子を
    起こさない）。"""

    @classmethod
    def setUpClass(cls):
        cls.f = fixture()

    def test_g1_constants_equal_fixed_eval(self):
        cfg63, sha63 = r63()
        self.assertEqual(detector.TRIAL_CONFIG, cfg63)
        self.assertEqual(detector.TRIAL_SHA256, sha63)
        self.assertEqual(
            detector.TRIAL_SHA256,
            "f4483423636ddeef00159e97245208e9ed6c454b41e27805171cce375a9d0a35",
        )
        self.assertEqual(m4_infer.sha256_file(HERE / T4MM), detector.TRIAL_SHA256)
        self.assertEqual(
            m4_infer.load_model(HERE / T4MM)["config"], detector.TRIAL_CONFIG
        )

    def run_guarded(self, mode, cfg, sha, model_path=None):
        with tempfile.TemporaryDirectory() as d:
            mark = pathlib.Path(d) / "started"
            fake = [sys.executable, "-I", "-c", f"open({str(mark)!r}, 'w').close()"]
            if mode == "live":
                head = ["--live", "--standalone"]
            else:
                head = ["--replay", "--no-rpc"]
            r, w = os.pipe()
            os.close(w)
            out, err = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stderr(err):
                    rc = detector.main(
                        head
                        + ["--trial", "h100m3", "--model", T4MM]
                        + ["--expect-config", cfg, "--expect-sha256", sha],
                        open_link=lambda: self.fail("RPC を開いた"),
                        live_argv=fake,
                        stdin_fd=r,
                        stdout=out,
                        model_path=model_path,
                    )
            finally:
                os.close(r)
            time.sleep(0.2)
            started = mark.exists()
        return rc, out.getvalue(), err.getvalue(), started

    def test_g2_wrong_expect_values_stop_before_start(self):
        cfg63, sha63 = r63()
        for mode in ("live", "replay"):
            for cfg, sha in (
                (CFG, M4_SHA),
                (cfg63, M4_SHA),
                (CFG, sha63),
                (CFG, self.f["syn_sha"]),
            ):
                with self.subTest(mode=mode, cfg=cfg[-9:], sha=sha[:4]):
                    rc, out, err, started = self.run_guarded(
                        mode, cfg, sha, model_path=self.f["syn"]
                    )
                    self.assertEqual(rc, detector.EXIT_MISMATCH)
                    self.assertEqual(out, "")
                    self.assertFalse(started)
                    self.assertIn("R63 の構成・重み（0053）と違うので始めない", err)
                    # 照合（重みを読む）より前に止まる
                    self.assertNotIn("重みの sha256", err)

    def test_g3_other_file_under_trial_name_stops(self):
        """期待の値が R63 でも、--model m4-t4mm-4.npz の中身が違えば止まる。"""
        cfg63, sha63 = r63()
        for mode in ("live", "replay"):
            with self.subTest(mode=mode):
                rc, out, err, started = self.run_guarded(
                    mode, cfg63, sha63, model_path=self.f["syn"]
                )
                self.assertEqual(rc, detector.EXIT_MISMATCH)
                self.assertEqual(out, "")
                self.assertFalse(started)
                self.assertIn("重みの sha256: 不一致", err)
                self.assertIn("照合が通らないので始めない", err)

    def test_g4_without_trial_expect_values_are_not_fixed(self):
        """--trial が無ければ期待の値の制限は無い（前と同じ。I3）。"""
        rc, lines, err = run_replay_inproc(
            [
                "--replay",
                "--no-rpc",
                "--expect-config",
                CFG,
                "--expect-sha256",
                self.f["syn_sha"],
            ],
            burst_pcm(2),
            self.f["syn"],
        )
        self.assertEqual(rc, 0, err)
        self.assertNotIn("R63 の構成・重み", err)


class TrialStaticTest(unittest.TestCase):
    """集計の経路が確率・陽性・LED・特徴量・波形を受けない・出さない（静的）。"""

    BANNED = ("prob", "pos", "led", "feat", "seg", "emit", "ring", "wav", "block")

    def tree(self):
        return ast.parse((HERE / "detector.py").read_text(encoding="utf-8"))

    def test_t10_trial_stats_has_no_window_values(self):
        tree = self.tree()
        (cls,) = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef) and n.name == "TrialStats"
        ]
        names = set()
        for node in ast.walk(cls):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
        for n in names:
            for b in self.BANNED:
                self.assertNotIn(b, n.lower(), n)
        src = ast.unparse(cls)
        for w in ("write", "stdout", "print(", "open("):
            self.assertNotIn(w, src)
        # Pipeline が stats に渡すのは proc・lat・backlog・c − anchor だけ
        calls = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func.value) in ("self.stats", "stats")
            ):
                calls.append(
                    (node.func.attr, tuple(ast.unparse(a) for a in node.args))
                )
        self.assertEqual(
            set(calls),
            {
                ("read_delay", ("c - self.anchor",)),
                ("window", ("proc", "lat", "backlog")),
                ("due", ()),
                (
                    "part_line",
                    (
                        "rpc.errors if rpc is not None else 0",
                        "getattr(src, 'overrun_lines', 0)",
                    ),
                ),
                (
                    "end_line",
                    (
                        "stop",
                        "end['rpc_errors']",
                        "end['overrun_lines']",
                        "end['cpu_s']",
                        "end['wall_s']",
                    ),
                ),
            },
        )


if __name__ == "__main__":
    unittest.main()
