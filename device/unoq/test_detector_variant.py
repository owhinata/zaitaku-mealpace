"""detector.py の --variant（R63 の評価の構成、Issue #63、plan #63 の 5 節 3、
docs/decisions/0055）のテスト。PC で合成だけ（data/ を使わない。記録の音声を使わない）。

- 受け付け: --standalone の無い --live（tools/record.py --candidate r63 の経路）、
  --live --standalone（service の既定、docs/decisions/0057）と --replay --no-rpc だけ。
  --trial・--replay --standalone・--standalone での --feat・--no-rpc・--selftest・ほかの重み・
  閉じた集合の外の名前は断る。--expect-config・--expect-sha256 が R63 の値でなければ入力を開く前に 2。
- H 行: hop_ms 100 と平らな鍵 variant・mean_n・led_hold_ms（--variant が無ければ鍵は無い）。
- 出力のキューの上限: 20 窓分（既定は 8 窓分のまま）。
- 再生（--replay --no-rpc --variant h100m3、--feat あり・なし）の窓は 100 ms おきで、PC の
  再計算（postprocess.causal_mean → post_mask(hop_s=0.1) → LedStepper(hold_ms=1900)。FEAT は
  features_np.mfe_and_feat）と一致する。
- ライブの記録の経路（偽の arecord・偽の McuLink）も 100 ms おきの窓を出す。
- 単独モード（--live --standalone --variant h100m3、偽の arecord・偽の McuLink、標準入力は
  /dev/null）の RPC の並びは、同じ入力の再生の D 行の led と同じ。標準出力は空、標準エラーは
  文だけで、始めに構成の行が 1 行ある（0057）。

既定の起動が取り込みの前（7009f19）と同じことは analysis/test_trial_main_crosscheck.py。

.venv/bin/python -B -m unittest discover -s device/unoq
"""

import contextlib
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

import audio_in
import detector
import features_np as fnp
import led_rule
import m4_infer
import postprocess
import test_detector as td  # 合成の PCM・合成の重み・偽の McuLink（関数と定数だけ）

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for _p in (ROOT / "tools", ROOT / "analysis"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
import features_v2  # noqa: E402
import throat_check  # noqa: E402
import trial_hop  # noqa: E402
import unoq_replay_check as urc  # noqa: E402

CFG, M4_SHA = td.CFG, td.M4_SHA
T4MM = "m4-t4mm-4.npz"
VAR = "h100m3"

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
_FIX = None


def setUpModule():
    audio_in.SWAPS_PATH = str(SWAPS)
    audio_in.CORE_PATTERN_PATH = str(CORE)
    audio_in.SYS_BLOCK = str(BLOCK)


def tearDownModule():
    audio_in.SWAPS_PATH, audio_in.CORE_PATTERN_PATH, audio_in.SYS_BLOCK = _REAL
    if _FIX is not None:
        _FIX["tmp"].cleanup()
    _TMP.cleanup()


def fixture():
    """合成の PCM（12 秒。振幅の大きい区間 10〜12 秒を含む）と合成の重み。"""
    global _FIX
    if _FIX is None:
        tmp = tempfile.TemporaryDirectory()
        wav = td.synth_pcm()[: 48000 * 20]
        arrays = td.synthetic_arrays(wav)
        syn = pathlib.Path(tmp.name) / "syn.npz"
        with open(syn, "wb") as f:
            np.savez(f, **arrays)
        _FIX = {
            "tmp": tmp,
            "wav": wav[: 48000 * 12],
            "syn": syn,
            "syn_sha": m4_infer.sha256_file(syn),
            "syn_model": m4_infer.load_model(syn),
        }
    return _FIX


@contextlib.contextmanager
def syn_r63_constants():
    """テストの間だけ、R63 の期待の構成・sha256 を合成の重み（陽性が出るように
    作ったもの）の値に差し替える（TRIAL_CONFIG・TRIAL_SHA256 が R63 の値であることは
    test_detector_trial.TrialGuardTest.test_g1、実物の重みでの起動は test_v5）。"""
    f = fixture()
    with mock.patch.object(detector, "TRIAL_CONFIG", CFG), mock.patch.object(
        detector, "TRIAL_SHA256", f["syn_sha"]
    ):
        yield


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


class RecOutput(detector.Output):
    """作られた Output を覚える（上限を見るため）。"""

    made = []

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        RecOutput.made.append(self)


def run_replay(argv, pcm, model_path=None):
    RecOutput.made = []
    r, th = feed_pipe(pcm)
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stderr(err), mock.patch.object(
            detector, "Output", RecOutput
        ):
            rc = detector.main(argv, stdin_fd=r, stdout=out, model_path=model_path)
    finally:
        os.close(r)
        th.join(timeout=30)
    limits = [o.limit for o in RecOutput.made]
    return rc, out.getvalue().splitlines(), err.getvalue(), limits


def pc_recompute(wav, model, feat):
    """PC の再計算（装置と同じ窓の格子、hop16 = 1600、anchor 0）。"""
    hop16, hop_s = 1600, 0.1
    x16 = throat_check.to_analysis({"fs": 48000, "wav": wav})
    x = (x16 / 32768.0).astype(np.float32)
    n = trial_hop.device_windows(len(wav), hop16)
    segs = [x[hop16 * k : hop16 * k + fnp.WINDOW_SAMPLES] for k in range(n)]
    M = np.stack([features_v2.mfe_one(s) for s in segs])
    prob = m4_infer.model_prob(model, M)
    cfg = model["cfg"]
    q = postprocess.causal_mean(prob, 3)
    pos = postprocess.post_mask(
        q,
        np.ones(n, bool),
        hop_s * np.arange(n),
        cfg["enter"],
        cfg["exit"],
        cfg["cap_s"],
        cfg["refractory_s"],
        hop_s=hop_s,
    )
    w = [100 * k for k in range(n)]
    st = led_rule.LedStepper(hold_ms=1900)
    led = [st.step(wi, int(pi)) for wi, pi in zip(w, pos)]
    out = {
        "window_t_ms": w,
        "prob": prob,
        "positive": pos.astype(int),
        "led": np.asarray(led, int),
    }
    if feat:
        out["feat"] = np.stack([fnp.mfe_and_feat(s)[1] for s in segs])
    return out


def variant_argv(head, cfg, sha, feat=False):
    return (
        head
        + (["--feat"] if feat else [])
        + ["--variant", VAR, "--model", T4MM]
        + ["--expect-config", cfg, "--expect-sha256", sha]
    )


class VariantArgsTest(unittest.TestCase):
    BASE = ["--expect-config", CFG, "--expect-sha256", M4_SHA]

    def parse(self, *args):
        return detector.parse_args(list(args) + self.BASE)

    def test_v1_accepts_record_path_and_replay(self):
        good = (
            ["--live"],
            ["--live", "--standalone"],
            ["--live", "--standalone", "--device", "hw:1"],
            ["--live", "--feat"],
            ["--live", "--no-rpc"],
            ["--live", "--feat", "--no-rpc"],
            ["--live", "--device", "hw:1"],
            ["--replay", "--no-rpc"],
            ["--replay", "--no-rpc", "--feat"],
        )
        for head in good:
            with self.subTest(args=head):
                a = self.parse(*head, "--variant", VAR, "--model", T4MM)
                self.assertEqual((a.variant, a.model, a.trial), (VAR, T4MM, None))

    def test_v2_refuses_other_forms(self):
        bad = (
            ["--live", "--standalone", "--variant", VAR],
            ["--live", "--standalone", "--variant", VAR, "--model", "m4-0038.npz"],
            ["--live", "--standalone", "--no-rpc", "--variant", VAR, "--model", T4MM],
            ["--live", "--standalone", "--feat", "--variant", VAR, "--model", T4MM],
            ["--live", "--standalone", "--trial", VAR, "--variant", VAR, "--model", T4MM],
            ["--replay", "--no-rpc", "--trial", VAR, "--variant", VAR, "--model", T4MM],
            ["--replay", "--variant", VAR, "--model", T4MM],
            ["--replay", "--no-rpc", "--standalone", "--variant", VAR, "--model", T4MM],
            ["--selftest", "--variant", VAR, "--model", T4MM],
            ["--live", "--variant", VAR],
            ["--live", "--variant", VAR, "--model", "m4-0038.npz"],
            ["--replay", "--no-rpc", "--variant", VAR],
            ["--live", "--variant", "h100m2", "--model", T4MM],
            ["--live", "--variant", "h250", "--model", T4MM],
            ["--live", "--variant", "", "--model", T4MM],
        )
        for args in bad:
            with self.subTest(args=args):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        self.parse(*args)
                self.assertEqual(cm.exception.code, 2)
        self.assertIsNone(self.parse("--replay").variant)
        self.assertIsNone(self.parse("--live").variant)

    def test_v3_constants_and_help(self):
        self.assertEqual(detector.VARIANTS, ("h100m3",))
        self.assertEqual(detector.VARIANT_STALL_WINDOWS, 20)
        self.assertEqual(
            detector.trial_params(VAR),
            {"variant": VAR, "hop_ms": 100, "mean_n": 3, "led_hold_ms": 1900},
        )
        # 2 秒分（既定 8 窓 × 250 ms と同じ時間）
        self.assertEqual(
            detector.VARIANT_STALL_WINDOWS * detector.trial_params(VAR)["hop_ms"],
            detector.STALL_WINDOWS * detector.HOP_MS,
        )
        self.assertEqual((detector.HOP16, detector.HOP_MS), (4000, 250))
        self.assertEqual(detector.STALL_WINDOWS, 8)
        self.assertEqual(detector.Output(2).limit, 16)
        self.assertEqual(detector.Output(3).limit, 24)
        self.assertEqual(detector.Output(2, stall_windows=20).limit, 40)
        ap_help = io.StringIO()
        with contextlib.redirect_stdout(ap_help), self.assertRaises(SystemExit):
            detector.parse_args(["--help"])
        self.assertNotIn("--variant", ap_help.getvalue())


class VariantReplayTest(unittest.TestCase):
    """--replay --no-rpc --variant h100m3 の出力 = PC の再計算。"""

    @classmethod
    def setUpClass(cls):
        cls.f = fixture()
        cls.pcm = cls.f["wav"].tobytes()

    def check(self, model_path, cfg, sha, model, feat, want_pos):
        rc, lines, err, limits = run_replay(
            variant_argv(["--replay", "--no-rpc"], cfg, sha, feat),
            self.pcm,
            model_path,
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(limits, [20 * (3 if feat else 2)])
        dev = urc.collect(lines)
        self.assertEqual(dev["bad"], 0)
        h = dev["H"]
        self.assertEqual(h["hop_ms"], 100)
        self.assertEqual(h["variant"], VAR)
        self.assertEqual(h["mean_n"], 3)
        self.assertEqual(h["led_hold_ms"], 1900)
        for k in ("trial", "trial_mean_n", "trial_led_hold_ms"):
            self.assertNotIn(k, h)
        self.assertEqual(h["window_ms"], 1000)
        self.assertFalse(h["rpc"])
        self.assertEqual(h["input"], "replay")
        if feat:
            self.assertEqual(h["feature_set"], fnp.FEAT82_SET)
        else:
            self.assertNotIn("feature_set", h)
        pc = pc_recompute(self.f["wav"], model, feat)
        w = [r[0] for r in dev["D"]]
        self.assertEqual(w, [100 * k for k in range(len(w))])
        self.assertEqual(len(w), trial_hop.device_windows(len(self.f["wav"]), 1600))
        self.assertEqual(w, pc["window_t_ms"])
        p = np.array([float(r[2]) for r in dev["D"]])
        self.assertLessEqual(float(np.abs(p - pc["prob"]).max()), 1e-5)
        self.assertEqual([r[3] for r in dev["D"]], list(pc["positive"]))
        self.assertEqual([r[4] for r in dev["D"]], list(pc["led"]))
        self.assertEqual([r[0] for r in dev["T"]], w)
        if feat:
            self.assertEqual(sorted(dev["F"]), w)
            F = np.array([dev["F"][x] for x in w])
            ref = pc["feat"]
            excess = np.abs(F - ref) - (urc.FEAT_ATOL + urc.FEAT_RTOL * np.abs(ref))
            self.assertEqual(int((excess > 0).sum()), 0)
            # F 行は D 行の直前
            kinds = "".join(ln[0] for ln in lines)
            self.assertEqual(kinds, "H" + "FDT" * len(w) + "E")
        else:
            self.assertEqual(dev["F"], {})
            kinds = "".join(ln[0] for ln in lines)
            self.assertEqual(kinds, "H" + "DT" * len(w) + "E")
        self.assertEqual(dev["E"]["windows"], len(w))
        self.assertEqual(dev["E"]["stop"], "eof")
        if want_pos:
            self.assertTrue(pc["positive"].any())
            self.assertIn(2, list(pc["led"]))
        # 試しの集計の行は出さない（標準エラーは既定の経路と同じ形）
        self.assertNotIn("試し", err)
        for ln in err.splitlines():
            self.assertTrue(ln.startswith("detector: "), ln)
        self.assertEqual(err.splitlines()[-1], "detector: 終わり（eof）")
        return dev, pc

    def test_v4_synthetic_weights_with_and_without_feat(self):
        f = self.f
        for feat in (False, True):
            with self.subTest(feat=feat), syn_r63_constants():
                self.check(f["syn"], CFG, f["syn_sha"], f["syn_model"], feat, True)

    def test_v5_t4mm_weights(self):
        model = m4_infer.load_model(HERE / T4MM)
        self.check(
            HERE / T4MM,
            detector.TRIAL_CONFIG,
            detector.TRIAL_SHA256,
            model,
            True,
            False,
        )

    def test_v6_default_start_has_no_variant_keys(self):
        for feat in (False, True):
            with self.subTest(feat=feat):
                rc, lines, err, limits = run_replay(
                    ["--replay", "--no-rpc"]
                    + (["--feat"] if feat else [])
                    + ["--expect-config", CFG, "--expect-sha256", M4_SHA],
                    self.pcm[: 48000 * 4 * 3],
                )
                self.assertEqual(rc, 0, err)
                self.assertEqual(limits, [8 * (3 if feat else 2)])
                h = json.loads(lines[0][2:])
                for k in ("variant", "mean_n", "led_hold_ms", "trial"):
                    self.assertNotIn(k, h)
                self.assertEqual(h["hop_ms"], 250)
                w = [int(ln.split()[1]) for ln in lines if ln.startswith("D ")]
                self.assertEqual(w, [250 * k for k in range(len(w))])
        # R63 の重み（--model m4-t4mm-4.npz）でも --variant が無ければ既定のまま
        rc, lines, err, limits = run_replay(
            [
                "--replay",
                "--no-rpc",
                "--model",
                T4MM,
                "--expect-config",
                detector.TRIAL_CONFIG,
                "--expect-sha256",
                detector.TRIAL_SHA256,
            ],
            self.pcm[: 48000 * 4 * 3],
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(limits, [16])
        h = json.loads(lines[0][2:])
        self.assertNotIn("variant", h)
        self.assertEqual(h["hop_ms"], 250)


class VariantGuardTest(unittest.TestCase):
    """--variant の期待の値は R63 の構成・重みだけ。違えば入力を開く前に 2（H 行
    なし、RPC を開かない、入力の子を起こさない）。"""

    @classmethod
    def setUpClass(cls):
        cls.f = fixture()

    def run_guarded(self, mode, cfg, sha, model_path=None):
        with tempfile.TemporaryDirectory() as d:
            mark = pathlib.Path(d) / "started"
            fake = [sys.executable, "-I", "-c", f"open({str(mark)!r}, 'w').close()"]
            head = {
                "live": ["--live"],
                "standalone": ["--live", "--standalone"],
                "replay": ["--replay", "--no-rpc"],
            }[mode]
            r, w = os.pipe()
            os.close(w)
            out, err = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stderr(err):
                    rc = detector.main(
                        variant_argv(head, cfg, sha),
                        open_link=lambda: self.fail("RPC を開いた"),
                        live_argv=fake,
                        stdin_fd=r,
                        stdout=out,
                        model_path=model_path,
                    )
            finally:
                os.close(r)
            started = mark.exists()
        return rc, out.getvalue(), err.getvalue(), started

    def test_v7_wrong_expect_values_stop_before_start(self):
        cfg63, sha63 = detector.TRIAL_CONFIG, detector.TRIAL_SHA256
        for mode in ("live", "standalone", "replay"):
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
                    self.assertIn(
                        "--variant の --expect-config・--expect-sha256 が R63 の構成・重み",
                        err,
                    )
                    self.assertNotIn("重みの sha256", err)

    def test_v8_other_file_under_r63_name_stops(self):
        for mode in ("live", "standalone", "replay"):
            with self.subTest(mode=mode):
                rc, out, err, started = self.run_guarded(
                    mode,
                    detector.TRIAL_CONFIG,
                    detector.TRIAL_SHA256,
                    model_path=self.f["syn"],
                )
                self.assertEqual(rc, detector.EXIT_MISMATCH)
                self.assertEqual(out, "")
                self.assertFalse(started)
                self.assertIn("重みの sha256: 不一致", err)


class VariantLiveTest(unittest.TestCase):
    """--live --variant h100m3（record.py の経路。偽の arecord・偽の McuLink、
    ハートビートあり）。標準入力を閉じて eof で止める。"""

    FAKE_SRC = td.StandaloneTest.FAKE_SRC  # 引数なし: 書いた後 30 秒待つ

    @classmethod
    def setUpClass(cls):
        cls.f = fixture()

    def run_live(self, extra, seconds=4, beat_s=2.5):
        pcm = self.f["wav"][48000 * 8 : 48000 * (8 + seconds)].tobytes()
        with tempfile.TemporaryDirectory() as d:
            pcm_path = pathlib.Path(d) / "pcm.raw"
            pcm_path.write_bytes(pcm)
            fake = [
                "sh",
                "-c",
                f'exec "{sys.executable}" -I -c "$0" "$@" < "{pcm_path}"',
                self.FAKE_SRC,
            ]
            r, w = os.pipe()
            stop = threading.Event()

            def beats():
                try:
                    t = 0.0
                    while t < beat_s and not stop.is_set():
                        os.write(w, b"\n")
                        stop.wait(0.2)
                        t += 0.2
                finally:
                    os.close(w)

            th = threading.Thread(target=beats, daemon=True)
            th.start()
            log, out, err = [], io.StringIO(), io.StringIO()
            RecOutput.made = []
            try:
                with contextlib.redirect_stderr(err), syn_r63_constants(), mock.patch.object(
                    detector, "Output", RecOutput
                ):
                    rc = detector.main(
                        variant_argv(["--live"] + extra, CFG, self.f["syn_sha"]),
                        open_link=lambda: td.FakeLink(log),
                        live_argv=fake,
                        stdin_fd=r,
                        stdout=out,
                        model_path=self.f["syn"],
                    )
            finally:
                stop.set()
                th.join(timeout=30)
                os.close(r)
        return rc, out.getvalue().splitlines(), err.getvalue(), log

    def check_lines(self, lines, feat, rpc):
        dev = urc.collect(lines)
        self.assertEqual(dev["bad"], 0)
        h = dev["H"]
        self.assertEqual(
            (h["hop_ms"], h["variant"], h["mean_n"], h["led_hold_ms"]),
            (100, VAR, 3, 1900),
        )
        self.assertEqual(h["input"], "live")
        self.assertEqual(h["rpc"], rpc)
        self.assertEqual(h["heartbeat_s"], detector.HEARTBEAT_S)
        self.assertNotIn("standalone", h)
        w = [r[0] for r in dev["D"]]
        n = trial_hop.device_windows(48000 * 4, 1600)
        self.assertEqual(len(w), n)
        self.assertEqual(sorted(set(np.diff(w).tolist())), [100])
        if feat:
            self.assertEqual(sorted(dev["F"]), w)
        else:
            self.assertEqual(dev["F"], {})
        self.assertEqual(dev["E"]["stop"], "eof")
        self.assertEqual(dev["E"]["windows"], n)
        self.assertIn(1, [r[3] for r in dev["D"]])
        return n

    def test_v9_record_path_feat_no_rpc(self):
        rc, lines, err, log = self.run_live(["--feat", "--no-rpc"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(log, [])
        self.assertEqual([o.limit for o in RecOutput.made], [60])
        self.check_lines(lines, True, False)
        self.assertNotIn("試し", err)

    def test_v10_record_path_with_rpc(self):
        rc, lines, err, log = self.run_live([])
        self.assertEqual(rc, 0, err)
        self.assertEqual([o.limit for o in RecOutput.made], [40])
        n = self.check_lines(lines, False, True)
        self.assertEqual(log[0], 0)
        self.assertEqual(log[-2:], [0, "close"])
        # 窓ごとに 1 回送る（ほかに 1 秒の無出力の消灯がありうる）
        self.assertGreaterEqual(len(log[1:-2]), n)
        self.assertIn(2, log)


def runs_of(seq, value):
    """seq の中で value が続く長さの並び。"""
    out, n = [], 0
    for x in seq:
        if x == value:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


class VariantStandaloneTest(unittest.TestCase):
    """--live --standalone --variant h100m3（service zaitaku-detector の既定、
    docs/decisions/0057）。偽の arecord・偽の McuLink、標準入力は /dev/null（systemd と
    同じ）。term_after 秒後の SIGTERM で止める。"""

    FAKE_SRC = td.StandaloneTest.FAKE_SRC  # 引数なし: 書いた後 30 秒待つ
    SECONDS = 4

    @classmethod
    def setUpClass(cls):
        cls.f = fixture()
        # 陽性の窓（顔 = 2）を含む 4 秒（VariantLiveTest と同じ区間）
        cls.pcm = cls.f["wav"][48000 * 8 : 48000 * (8 + cls.SECONDS)].tobytes()
        with syn_r63_constants():
            rc, lines, err, _ = run_replay(
                variant_argv(["--replay", "--no-rpc"], CFG, cls.f["syn_sha"]),
                cls.pcm,
                cls.f["syn"],
            )
        assert rc == 0, err
        cls.replay = urc.collect(lines)
        # 窓ごとの prob（行に書かれた文字列のまま）
        cls.probs = [ln.split()[3] for ln in lines if ln.startswith("D ")]
        cls.res = cls.run_standalone()

    @classmethod
    def run_standalone(cls, term_after=4.0):
        """(rc, 標準出力, 標準エラー, 偽の McuLink の記録)。"""
        with tempfile.TemporaryDirectory() as d:
            pcm_path = pathlib.Path(d) / "pcm.raw"
            pcm_path.write_bytes(cls.pcm)
            fake = [
                "sh",
                "-c",
                f'exec "{sys.executable}" -I -c "$0" "$@" < "{pcm_path}"',
                cls.FAKE_SRC,
            ]
            null = os.open(os.devnull, os.O_RDONLY)
            timer = threading.Timer(
                term_after, os.kill, (os.getpid(), detector.signal.SIGTERM)
            )
            log, out, err = [], io.StringIO(), io.StringIO()
            timer.start()
            try:
                with contextlib.redirect_stderr(err), syn_r63_constants():
                    rc = detector.main(
                        variant_argv(
                            ["--live", "--standalone"], CFG, cls.f["syn_sha"]
                        ),
                        open_link=lambda: td.FakeLink(log),
                        live_argv=fake,
                        stdin_fd=null,
                        stdout=out,
                        model_path=cls.f["syn"],
                    )
            finally:
                timer.cancel()
                os.close(null)
        return rc, out.getvalue(), err.getvalue(), log

    def test_v11_rpc_sequence_matches_replay_led(self):
        rc, out, err, log = self.res
        self.assertEqual(rc, 0, err)
        self.assertEqual(out, "")
        led = [r[4] for r in self.replay["D"]]
        n = trial_hop.device_windows(48000 * self.SECONDS, 1600)
        self.assertEqual(len(led), n)
        self.assertIn(f"終わり（signal）windows={n} ", err)
        self.assertIn("rpc_errors=0", err)
        self.assertIn("overrun_lines=0", err)
        # 最初の消灯、窓ごとの led（再生と同じ並び）、（窓が止まって 1 秒の消灯）、
        # 最後の消灯と close
        self.assertEqual(log[0], 0)
        self.assertEqual(log[1 : 1 + n], led)
        self.assertIn(log[1 + n :], ([0, "close"], [0, 0, "close"]))
        # 緑の保持（1900 ms）: 続く緑の長さが再生と同じ（保持そのものは Detector の
        # テストが受け持つ）
        self.assertTrue(runs_of(led, 2))
        self.assertEqual(runs_of(log[1 : 1 + n], 2), runs_of(led, 2))

    def test_v12_stderr_has_config_line_and_no_window_values(self):
        rc, out, err, _ = self.res
        self.assertEqual(rc, 0, err)
        lines = err.splitlines()
        i = [k for k, ln in enumerate(lines) if "単独モードで始める" in ln]
        self.assertEqual(len(i), 1)
        self.assertEqual(
            lines[i[0] + 1],
            "detector: 構成: --variant h100m3（ホップ 100 ms、直近 3 窓の平均、"
            "緑の保持 1900 ms）、重み m4-t4mm-4.npz",
        )
        self.assertEqual(sum("構成: --variant" in ln for ln in lines), 1)
        self.assertNotIn("試し", err)
        for ln in lines:
            with self.subTest(line=ln[:40]):
                self.assertTrue(ln.startswith("detector: "), ln)
                body = ln[len("detector: ") :]
                self.assertIsNone(re.match(r"[HFDTE] ", body), ln)
        self.assertTrue(self.probs)
        for p in self.probs:
            if len(p) >= 6:  # 短い値（0 など）は文の数と紛れる
                self.assertNotIn(p, err)


if __name__ == "__main__":
    unittest.main()
