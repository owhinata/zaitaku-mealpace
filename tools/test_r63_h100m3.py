"""record.py・unoq_session_check.py・unoq_replay_check.py の --candidate r63 の
h100m3（ホップ 100 ms＋直近 3 窓の平均、docs/decisions/0055）と、--candidate を
省いた既定の経路が取り込みの前（7009f19）と同じであることを、合成のデータだけで
確かめる。

実行: python -m unittest discover -s tools -v
data/raw/ は読み書きしない。実機・ssh は使わない。検出器（device/unoq/detector.py）
の --variant は呼ばず、H 行は合成の辞書で与える。
"""

from __future__ import annotations
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np

import record
import test_record_unoq as tru
import trial_hop
import unoq_replay_check as urc
import unoq_session_check as usc

REPO = Path(__file__).resolve().parent.parent
BASE_COMMIT = "7009f19"  # trial/hop-100ms の取り込みの前（0055 の 3）
POST = {"variant": "h100m3", "hop_ms": 100, "mean_n": 3, "led_hold_ms": 1900}


class V1ExpectedAndArgs(unittest.TestCase):
    def test_expected_unoq(self):
        m4 = record.expected_unoq()
        for k in ("variant", "hop_ms", "mean_n", "led_hold_ms", "candidate"):
            self.assertNotIn(k, m4)
        self.assertEqual(record.expected_hop_ms(m4), 250)
        exp = record.expected_unoq("r63")
        self.assertEqual({k: exp[k] for k in POST}, POST)
        self.assertEqual(record.expected_hop_ms(exp), 100)
        self.assertEqual(record.UNOQ_HOP_MS, 250)

    def test_detector_args(self):
        m4 = record.expected_unoq()
        exp = record.expected_unoq("r63")
        for args in (
            record.detector_args("hw:0", True, True, m4),
            record.detector_args("hw:0", False, False, m4),
            record.detector_args(None, True, True, m4, mode="--replay"),
        ):
            self.assertNotIn("--variant", args)
            self.assertNotIn("--model", args)
        live = record.detector_args("hw:0", True, True, exp)
        self.assertEqual(
            live[: live.index("--expect-config")],
            ["--live", "--device", "hw:0", "--feat", "--no-rpc", "--model",
             "m4-t4mm-4.npz", "--variant", "h100m3"],
        )
        replay = record.detector_args(None, False, True, exp, mode="--replay")
        self.assertEqual(
            replay[: replay.index("--expect-config")],
            ["--replay", "--no-rpc", "--model", "m4-t4mm-4.npz", "--variant", "h100m3"],
        )

    def test_variant_error(self):
        m4 = record.expected_unoq()
        exp = record.expected_unoq("r63")
        good = dict(POST)
        self.assertIsNone(record.variant_error(good, exp))
        self.assertIsNone(record.variant_error({"hop_ms": 250}, m4))
        self.assertIsNone(record.variant_error({}, m4))
        for k, v in (
            ("hop_ms", 250),
            ("variant", "h100m2"),
            ("mean_n", 2),
            ("led_hold_ms", 1750),
            ("led_hold_ms", "1900"),
        ):
            with self.subTest(k=k, v=v):
                err = record.variant_error(dict(good, **{k: v}), exp)
                self.assertIn(k, err)
                self.assertIn("R63_POST", err)
        for k in POST:
            with self.subTest(missing=k):
                h = dict(good)
                del h[k]
                self.assertIn(k, record.variant_error(h, exp))
        # 既定（M4）に候補の後処理の H 行が来たら誤り
        for k in ("variant", "mean_n", "led_hold_ms"):
            with self.subTest(default_with=k):
                self.assertIn(k, record.variant_error({k: POST[k]}, m4))

    def test_window_loss(self):
        w100 = [100 * k for k in range(50)]
        self.assertEqual(record.window_loss(w100, hop_ms=100), (0, 0.0))
        # 1 窓（100 ms）抜け: 差 200 ≥ 150
        gap = w100[:10] + w100[11:]
        lost, rate = record.window_loss(gap, hop_ms=100)
        self.assertEqual(lost, 1)
        self.assertAlmostEqual(rate, 1 / 50)
        # 既定は 250 ms のまま（200 ms の差は飛びにならない）
        self.assertEqual(record.window_loss(gap), (0, 0.0))
        w250 = [250 * k for k in range(20)]
        self.assertEqual(record.window_loss(w250[:5] + w250[7:]), (2, 2 / 20))
        self.assertEqual(record.window_loss(w250, hop_ms=100)[0], 19)


class V2RecordMain(unittest.TestCase):
    """record.py --unoq-detector の起動から meta.json まで（偽の子）。"""

    setUp = tru.UnoqMainTest.setUp
    run_main = tru.UnoqMainTest.run_main
    sessions = tru.UnoqMainTest.sessions
    one = tru.UnoqMainTest.one

    def meta(self):
        return json.loads((self.one() / "meta.json").read_text(encoding="utf-8"))

    def test_r63_meta_and_args(self):
        code, out = self.run_main(
            "--cond", "water", "--candidate", "r63", "--feat", "--no-rpc",
            "--duration", "0.5",
        )
        self.assertEqual(code, 0, out)
        (call,) = [c for c in self.calls if c[0] == "detector"]
        self.assertEqual(call[2][call[2].index("--variant") + 1], "h100m3")
        meta = self.meta()
        self.assertEqual({k: meta[k] for k in POST}, POST)
        self.assertEqual(meta["candidate"], "r63")
        self.assertEqual(meta["windows_lost"], 0)  # 偽の子は 100 ms ごと
        self.assertEqual(meta["unoq_detector"]["header"]["variant"], "h100m3")

    def test_r63_lost_windows_use_100ms(self):
        # 偽の子が 250 ms ごとに出すと、100 ms の格子では飛びになる
        code, out = self.run_main(
            "--cond", "water", "--candidate", "r63", "--duration", "0.5",
            det={"hop": 250},
        )
        self.assertEqual(code, 0, out)
        meta = self.meta()
        self.assertGreater(meta["windows"], 1)
        self.assertEqual(meta["windows_lost"], meta["windows"] - 1)

    def test_default_meta_unchanged(self):
        code, out = self.run_main("--cond", "water", "--duration", "0.3")
        self.assertEqual(code, 0, out)
        (call,) = [c for c in self.calls if c[0] == "detector"]
        self.assertNotIn("--variant", call[2])
        meta = self.meta()
        self.assertEqual(meta["hop_ms"], 250)
        for k in ("variant", "mean_n", "led_hold_ms", "candidate"):
            self.assertNotIn(k, meta)

    def test_header_mismatch_does_not_start(self):
        r63_h = tru.good_header(candidate="r63")
        for args, h, want in (
            (("--candidate", "r63"), dict(r63_h, hop_ms=250), "hop_ms"),
            (("--candidate", "r63"), dict(r63_h, mean_n=2), "mean_n"),
            (("--candidate", "r63"), {k: v for k, v in r63_h.items() if k != "variant"},
             "variant"),
            # 既定（M4）に variant のある H 行
            ((), dict(tru.good_header(), variant="h100m3"), "variant"),
        ):
            with self.subTest(args=args, want=want):
                self.calls.clear()
                code, out = self.run_main("--cond", "water", *args, det={"header": h})
                self.assertEqual(code, 1, out)
                self.assertIn(want, out)
                self.assertIn("記録を始めません", out)
                self.assertEqual(self.sessions(), [])


def r63_meta_full(feat: bool = True) -> dict:
    """tru.r63_meta() の H 行を、記録の前の照合を通る完全な H 行にしたもの。"""
    meta = tru.r63_meta()
    meta["unoq_detector"]["header"] = tru.good_header(
        feat=feat, no_rpc=True, candidate="r63"
    )
    return meta


def r63_session(root: Path, name: str, **kw) -> Path:
    meta = r63_meta_full(kw.get("feat", True))
    meta.update(kw.pop("meta", {}))
    return tru.make_device_session(
        root, name=name, hop=kw.pop("hop", 100), n=kw.pop("n", 100), meta=meta, **kw
    )


class V3SessionCheck(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def items(self, d, cand="r63"):
        out = usc.analyze(d, cand)
        text = "\n".join(out)
        self.assertNotIn(tru.MARK_PROB, text)
        self.assertNotIn(tru.MARK_FEAT, text)
        shutil.rmtree(d)
        return {ln.split(".")[0]: ln for ln in out if ln[:1].isdigit()}

    @contextlib.contextmanager
    def period(self, frm="20261207", t="18:40", to="20261210"):
        """期間を埋めた後の定数（合成の値。0053 の R63-EVAL-WINDOW を埋めたときの形）。"""
        fe, _, _ = record.analysis_modules()
        with (
            mock.patch.object(fe, "R63_EVAL_FROM", frm),
            mock.patch.object(fe, "R63_EVAL_FROM_TIME", t),
            mock.patch.object(fe, "R63_EVAL_TO", to),
        ):
            yield

    def test_clean_r63_meal(self):
        with self.period():
            got = self.items(r63_session(self.root, "20261207-184500_self_meal"))
        for k in ("1", "2", "3", "4", "5", "6", "7", "8", "10"):
            with self.subTest(k):
                self.assertTrue(got[k].endswith("→ 当たらない"), got[k])
        self.assertIn("すべて合う", got["7"])
        self.assertIn("2026-12-07T18:45:00+09:00", got["10"])
        self.assertIn("from 2026-12-07T18:40+09:00", got["10"])

    def test_loss_counted_with_100ms(self):
        # 100 窓のうち 2 窓抜け（2%）→ 当たる。250 ms で数えると当たらない間隔
        got = self.items(
            r63_session(self.root, "20261207-184500_self_meal", skip=(50, 51))
        )
        self.assertIn("2 窓", got["1"])
        self.assertTrue(got["1"].endswith("→ 当たる"), got["1"])
        # 250 ms ごとのセッションを r63 として読むと、取りこぼしに当たる
        d = tru.make_device_session(
            self.root, name="20261207-184500_self_meal", n=40, meta=tru.r63_meta()
        )
        got = self.items(d)
        self.assertTrue(got["1"].endswith("→ 当たる"), got["1"])

    def test_item7_post_values(self):
        cases = [
            ({"hop_ms": 250}, "hop_ms = 100（meta.json）"),
            ({"variant": None}, "variant = h100m3（meta.json）"),
            ({"mean_n": 2}, "mean_n = 3（meta.json）"),
            ({"led_hold_ms": 1900.0}, "led_hold_ms = 1900（meta.json）"),
        ]
        for over, want in cases:
            with self.subTest(want):
                got = self.items(
                    r63_session(self.root, "20261207-184500_self_meal", meta=over)
                )
                self.assertTrue(got["7"].endswith("→ 当たる"), got["7"])
                self.assertIn(want, got["7"])
        for k in POST:
            with self.subTest(header=k):
                m = r63_meta_full()
                del m["unoq_detector"]["header"][k]
                got = self.items(r63_session(self.root, "20261207-184500_self_meal", meta=m))
                self.assertTrue(got["7"].endswith("→ 当たる"), got["7"])
                self.assertIn(f"{k} = {POST[k]}（H 行）", got["7"])

    def test_item7_grid(self):
        name = "20261207-184500_self_meal"
        # 101 ms の等間隔: 1（≥150 ms）にも 3（逆行・1000 ms 超）にも当たらないが、7 に当たる
        got = self.items(r63_session(self.root, name, hop=101))
        self.assertTrue(got["1"].endswith("→ 当たらない"), got["1"])
        self.assertTrue(got["3"].endswith("→ 当たらない"), got["3"])
        self.assertTrue(got["7"].endswith("→ 当たる"), got["7"])
        self.assertIn("隣との差がちょうど 100 ms（0055 の D7。1 つでも違えば採点が止まるので採用しない）", got["7"])
        self.assertIn("100 ms でない所 99 個", got["7"])
        # 250 ms の格子: 7 に当たる
        got = self.items(r63_session(self.root, name, hop=250, n=40))
        self.assertTrue(got["7"].endswith("→ 当たる"), got["7"])
        self.assertIn("隣との差がちょうど 100 ms（0055 の D7。1 つでも違えば採点が止まるので採用しない）", got["7"])
        # 1 窓の取りこぼし（差 200 ms）: 1 は 1% 未満で当たらないが、7 は D7 どおり当たる
        got = self.items(r63_session(self.root, name, n=200, skip=(50,)))
        self.assertIn("1 窓", got["1"])
        self.assertTrue(got["1"].endswith("→ 当たらない"), got["1"])  # 0.5% < 1%
        self.assertTrue(got["7"].endswith("→ 当たる"), got["7"])
        self.assertIn("隣との差がちょうど 100 ms（0055 の D7。1 つでも違えば採点が止まるので採用しない）", got["7"])
        self.assertIn("100 ms でない所 1 個", got["7"])

    def test_item7_header(self):
        name = "20261207-184500_self_meal"
        for desc, edit, want in (
            ("missing", lambda m: m["unoq_detector"].pop("header"), "H 行（meta.json の unoq_detector.header）が無い"),
            ("empty", lambda m: m["unoq_detector"].update(header={}), "H 行（meta.json の unoq_detector.header）が無い"),
            ("code", lambda m: m["unoq_detector"]["header"].update(code_sha256="0" * 64), "code_sha256"),
            ("model", lambda m: m["unoq_detector"]["header"].update(model_sha256="0" * 64), "model_sha256"),
            ("config", lambda m: m["unoq_detector"]["header"].update(m4_config="x"), "m4_config"),
            ("rpc", lambda m: m["unoq_detector"]["header"].update(rpc=True), "rpc"),
            ("feat", lambda m: m["unoq_detector"]["header"].update(feature_names=["f"] * 81), "feature_names"),
        ):
            with self.subTest(desc):
                m = r63_meta_full()
                edit(m)
                got = self.items(r63_session(self.root, name, meta=m))
                self.assertTrue(got["7"].endswith("→ 当たる"), got["7"])
                self.assertIn(want, got["7"])
        # 既定（M4）の 7 は H 行を見ない（文は前のまま）
        got = self.items(tru.make_device_session(self.root, name=name), None)
        self.assertEqual(got["7"], "7. 装置・構成・FEAT: すべて合う → 当たらない")

    def test_item10_period(self):
        name_ok = "20261207-184000_self_meal"
        # 期間が未定（定数を None に差し替える）: 当たる（ほかの項目は別の行で読める）
        with self.period(frm=None, t=None):
            got = self.items(r63_session(self.root, name_ok))
        self.assertIn("期間が未定", got["10"])
        self.assertTrue(got["10"].endswith("→ 当たる"), got["10"])
        for k in ("1", "2", "3", "4", "7"):
            self.assertTrue(got[k].endswith("→ 当たらない"), got[k])
        for name, hit in (
            ("20261207-183959_self_meal", True),  # from の前
            ("20261207-184000_self_meal", False),  # from ちょうど
            ("20261210-235959_self_meal", False),  # to の日の終わり
            ("20261211-000000_self_meal", True),  # to の後
            ("20261206-200000_self_meal", True),  # 前の日
        ):
            with self.subTest(name):
                with self.period():
                    got = self.items(r63_session(self.root, name))
                self.assertTrue(
                    got["10"].endswith("→ 当たる" if hit else "→ 当たらない"), got["10"]
                )

    def test_item10_not_applied_to_water(self):
        # 期間を埋める前の着けた water: 10 は当てない。1〜4・7 はそれぞれ読める
        got = self.items(r63_session(self.root, "20261207-150000_self_water"))
        self.assertIn("評価の meal ではない", got["10"])
        self.assertTrue(got["10"].endswith("→ 当てない"), got["10"])
        for k in ("1", "2", "3", "4", "7"):
            self.assertTrue(got[k].endswith("→ 当たらない"), got[k])

    def test_default_has_no_item10_and_250ms(self):
        got = self.items(
            tru.make_device_session(self.root, name="20261207-184500_self_meal"), None
        )
        self.assertNotIn("10", got)
        self.assertTrue(got["1"].endswith("→ 当たらない"), got["1"])
        self.assertEqual(got["7"], "7. 装置・構成・FEAT: すべて合う → 当たらない")


class FakeModelProb:
    """m4_infer.model_prob の代わり。窓ごとに決めた確率を返す（重みを読まない）。"""

    def __init__(self, seq):
        self.seq = np.asarray(seq, dtype=np.float32)

    def __call__(self, model, M):
        return self.seq[: len(M)].copy()


def synth_wav(seconds: float, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(48000 * seconds)
    return (rng.standard_normal((n, 2)) * 300).astype(np.int16)


class V4ReplayRecompute(unittest.TestCase):
    CFG = {"enter": 0.85, "exit": 0.65, "cap_s": None, "refractory_s": 0.5}

    def probs(self, n):
        # 1 窓だけの高い値（平均で消える）と、続く高い値（平均でも残る）
        p = np.full(n, 0.1, np.float32)
        p[5] = 0.99
        p[20:30] = 0.97
        p[60:62] = 0.95
        return p

    def test_recompute_100ms_matches_trial_hop(self):
        wav = synth_wav(9.0)
        n = urc.device_windows(len(wav), 1600)
        self.assertEqual(n, trial_hop.device_windows(len(wav), 1600))
        self.assertEqual(n, (((len(wav) - 1 - 30) // 3 + 1) - 16000) // 1600 + 1)
        model = {"cfg": self.CFG}
        fake = FakeModelProb(self.probs(n))
        _, m4_infer, _ = record.analysis_modules()
        with mock.patch.object(m4_infer, "model_prob", fake):
            got = urc.recompute(wav, model, False, **urc.post_args(record.expected_unoq("r63")))
            ref = trial_hop.recompute(wav, model, "h100m3")
        self.assertEqual(got["window_t_ms"], [100 * k for k in range(n)])
        self.assertEqual(got["window_t_ms"], ref["window_t_ms"])
        np.testing.assert_array_equal(got["prob"], ref["prob"])
        np.testing.assert_array_equal(got["positive"], ref["positive"])
        np.testing.assert_array_equal(got["led"], ref["led"])
        # prob は平均の前（装置の D 行と同じ）
        np.testing.assert_array_equal(got["prob"], self.probs(n))
        # 1 窓だけの高い値は平均で 0.85 に届かない
        self.assertEqual(int(got["positive"][5]), 0)
        self.assertEqual(int(got["positive"][22]), 1)
        self.assertEqual(int(got["positive"][:20].sum()), 0)
        # 手で: causal_mean → post_mask(hop_s=0.1) → LedStepper(1900)
        import postprocess, led_rule

        q = postprocess.causal_mean(self.probs(n), 3)
        pos = postprocess.post_mask(
            q, np.ones(n, bool), 0.1 * np.arange(n), 0.85, 0.65, None, 0.5, hop_s=0.1
        )
        np.testing.assert_array_equal(got["positive"], pos.astype(int))
        stp = led_rule.LedStepper(hold_ms=1900)
        led = [stp.step(w, int(p)) for w, p in zip(got["window_t_ms"], pos)]
        np.testing.assert_array_equal(got["led"], led)

    def test_default_recompute_unchanged_and_no_post_args(self):
        self.assertEqual(urc.post_args(record.expected_unoq()), {})
        self.assertEqual(urc.device_windows(48000 * 5), urc.device_windows(48000 * 5, 4000))
        wav = synth_wav(6.0, seed=1)
        n = urc.device_windows(len(wav))
        model = {"cfg": self.CFG}
        _, m4_infer, _ = record.analysis_modules()
        with mock.patch.object(m4_infer, "model_prob", FakeModelProb(self.probs(n))):
            got = urc.recompute(wav, model)
        import postprocess, led_rule

        pos = postprocess.post_mask(
            self.probs(n), np.ones(n, bool), 0.25 * np.arange(n), 0.85, 0.65, None, 0.5
        )
        w = [250 * k for k in range(n)]
        self.assertEqual(got["window_t_ms"], w)
        np.testing.assert_array_equal(got["positive"], pos.astype(int))
        np.testing.assert_array_equal(got["led"], led_rule.led_states(w, pos.astype(int)))


# 既定の経路（--candidate なし）の値を、与えた木（tools・analysis・device/unoq）で
# 計算して JSON で出す。今の木と 7009f19 の木で同じ結果になることを見る。
DEFAULT_PROBE = r'''
import json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
root = Path(sys.argv[1]); work = Path(sys.argv[2])
sys.path[:0] = [str(root / "tools"), str(root / "analysis")]
import numpy as np
import record, unoq_session_check, unoq_replay_check
fixed_eval, m4_infer, _ = record.analysis_modules()
out = {}
exp = record.expected_unoq()
out["expected"] = {k: v for k, v in exp.items() if k != "code_sha256"}
args = []
for feat in (False, True):
    for no_rpc in (False, True):
        args.append(record.detector_args("hw:CARD=Audio,DEV=0", feat, no_rpc, exp))
args.append(record.detector_args(None, True, True, exp, mode="--replay"))
out["args"] = [[x if x != exp["code_sha256"] else "CODE" for x in a] for a in args]
ws = [[250 * k for k in range(40)], [0, 250, 750, 1000, 2000, 2100, 2350], [0], []]
out["loss"] = [list(record.window_loss(w)) for w in ws]
out["hop"] = record.UNOQ_HOP_MS
# meta.json（finish_unoq）
sess = record.UnoqSession(work / "out", "self", "water", "p", "b", True)
st = {"gap_open": False, "last_d": None, "rows": [(250 * k, 250 * k + 1040, 250 * k + 50) for k in range(20) if k != 7],
      "offset": -990, "timing": [(50000, 60000, 1, 0)] * 19, "marks": [-990], "end": {"stop": "eof"},
      "bad": 0, "gaps": []}
stream = SimpleNamespace(proc=SimpleNamespace(returncode=0), hb_sent=3, hb_errors=0)
a = SimpleNamespace(feat=True, no_rpc=True)
with mock.patch.object(record, "measure_rtt", lambda *x: {"n": 1, "median_ms": 5.0, "max_ms": 6.0}), \
     mock.patch("builtins.print"):
    record.finish_unoq(a, st, sess, stream, exp, {"fw": "unoq-detector"}, 0.5, ["ssh", "cmd"],
                       {"n": 1, "median_ms": 5.0, "max_ms": 6.0}, "mix", None, "duration", "h", "hw:0")
meta = json.loads((sess.dir / "meta.json").read_text(encoding="utf-8"))
meta.pop("firmware_sha", None)
meta["code_sha256"] = None
out["meta"] = meta
# unoq_session_check（既定）
lines = unoq_session_check.analyze(work / sys.argv[3])
out["session_check"] = lines
# unoq_replay_check（既定）
rng = np.random.default_rng(3)
wav = (rng.standard_normal((48000 * 7, 2)) * 300).astype(np.int16)
n = unoq_replay_check.device_windows(len(wav))
p = np.full(n, 0.1, np.float32); p[4] = 0.99; p[10:14] = 0.97
with mock.patch.object(m4_infer, "model_prob", lambda model, M: p[: len(M)].copy()):
    r = unoq_replay_check.recompute(wav, {"cfg": {"enter": 0.85, "exit": 0.65, "cap_s": None, "refractory_s": 0.5}}, True)
out["replay"] = {"n": n, "w": list(r["window_t_ms"]), "pos": r["positive"].tolist(),
                 "led": np.asarray(r["led"]).tolist(), "prob": np.asarray(r["prob"]).tolist(),
                 "feat_sum": float(np.asarray(r["feat"], dtype=np.float64).sum())}
print(json.dumps(out, ensure_ascii=False, sort_keys=True, default=str))
'''


class V5DefaultPathSameAsBase(unittest.TestCase):
    """--candidate を省いた道具の既定の経路が、取り込みの前（7009f19）と同じ（0055 の 3）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.base = cls.tmp / "base"
        cls.base.mkdir()
        try:
            arc = subprocess.run(
                ["git", "-C", str(REPO), "archive", BASE_COMMIT, "tools", "analysis", "device/unoq"],
                capture_output=True, check=True, timeout=60,
            )
            subprocess.run(
                ["tar", "-x", "-C", str(cls.base)], input=arc.stdout, check=True, timeout=60
            )
        except (OSError, subprocess.SubprocessError) as e:
            cls._tmp.cleanup()
            raise unittest.SkipTest(f"git archive {BASE_COMMIT} が使えない: {e}")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def probe(self, root: Path) -> dict:
        work = Path(tempfile.mkdtemp(dir=self.tmp))
        name = "20261207-184500_self_meal"
        tru.make_device_session(work, name=name, skip=(10,))
        (work / "out").mkdir()
        r = subprocess.run(
            [sys.executable, "-I", "-B", "-c", DEFAULT_PROBE, str(root), str(work), name],
            capture_output=True, text=True, timeout=300, cwd=str(REPO),
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        )
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_same_as_base(self):
        now = self.probe(REPO)
        base = self.probe(self.base)
        self.assertEqual(sorted(now), sorted(base))
        for k in base:
            with self.subTest(k):
                self.assertEqual(now[k], base[k])
        self.assertEqual(now["meta"]["hop_ms"], 250)
        self.assertNotIn("variant", now["meta"])


if __name__ == "__main__":
    unittest.main()
