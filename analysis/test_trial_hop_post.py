"""試し（Issue #64、docs/decisions/0054）の後処理のテスト。合成の確率だけ（data/ を
使わない）。

- CausalMean・causal_mean が素朴な式と一致する。
- ホップ 0.1 秒の不応期（陰性 4 窓で抑え、5 窓で新しい目安）、格子の検査。
- LedStepper(hold_ms=1900) がホップ 100 ms で緑を 2.0 秒保つ。
- 既定の引数（I3）: post_mask(hop_s=0.25)・Detector(hop_s=0.25, mean_n=1,
  led_hold_ms=1750)・LedStepper(hold_ms=1750) が既定と同じ。

.venv/bin/python -B -m unittest discover -s analysis
"""

from __future__ import annotations
import unittest
from pathlib import Path

import numpy as np

import led_rule, m4_infer, postprocess as pp

HERE = Path(__file__).resolve().parent
R63_MODEL = HERE / "models" / "m4-t4mm-4.npz"


class CausalMeanTest(unittest.TestCase):
    def test_matches_naive_formula(self):
        rng = np.random.default_rng(64)
        p = rng.random(500)
        for n in (1, 2, 3):
            with self.subTest(n=n):
                got = pp.causal_mean(p, n)
                want = np.array(
                    [np.mean(p[max(0, k - n + 1) : k + 1]) for k in range(len(p))]
                )
                self.assertEqual(got.dtype, np.float64)
                self.assertLessEqual(float(np.abs(got - want).max()), 1e-12)
                st = pp.CausalMean(n)
                self.assertEqual([st.step(v) for v in p], got.tolist())
        # n = 1 は値そのまま
        self.assertEqual(pp.causal_mean(p, 1).tolist(), p.tolist())
        # 起動直後はそこまでの窓だけ
        st = pp.CausalMean(3)
        self.assertEqual(st.step(0.9), 0.9)
        self.assertEqual(st.step(0.3), (0.9 + 0.3) / 2)
        self.assertEqual(st.step(0.6), (0.9 + 0.3 + 0.6) / 3)
        self.assertEqual(st.step(0.0), (0.3 + 0.6 + 0.0) / 3)

    def test_rejects_other_n(self):
        for n in (0, 4, -1, 1.0, 2.5, True, "2", None):
            with self.subTest(n=n), self.assertRaises(ValueError):
                pp.CausalMean(n)
        self.assertEqual(pp.CausalMean(np.int64(2)).n, 2)


class Hop100PostTest(unittest.TestCase):
    ENTER, EXIT, REF = 0.85, 0.65, 0.5

    def mask(self, prob):
        n = len(prob)
        return pp.post_mask(
            prob,
            np.ones(n, bool),
            0.1 * np.arange(n),
            self.ENTER,
            self.EXIT,
            None,
            self.REF,
            hop_s=0.1,
        ).astype(int).tolist()

    def test_refractory_four_negatives_suppress_five_start_new(self):
        hi, lo = 0.9, 0.1
        # 陰性 4 窓（0.5 秒）を挟む: 抑える
        self.assertEqual(
            self.mask([hi, lo, lo, lo, lo, hi, hi]), [1, 0, 0, 0, 0, 0, 0]
        )
        # 陰性 5 窓（0.6 秒）: 新しい目安
        self.assertEqual(
            self.mask([hi, lo, lo, lo, lo, lo, hi, hi]),
            [1, 0, 0, 0, 0, 0, 1, 1],
        )
        # 抑えた塊の最後の窓から数え直す（陰性 5 窓の後でも、直前が抑えた塊なら
        # その最後から 0.6 秒）
        self.assertEqual(
            self.mask([hi, lo, lo, lo, lo, hi, lo, lo, lo, lo, lo, hi]),
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        )
        # PostStepper を手で回しても同じ
        st = pp.PostStepper(self.ENTER, self.EXIT, None, self.REF, hop_s=0.1)
        seq = [hi, lo, lo, lo, lo, lo, hi]
        self.assertEqual(
            [int(st.step(p, True, 0.1 * k)) for k, p in enumerate(seq)],
            [1, 0, 0, 0, 0, 0, 1],
        )

    def test_grid_must_be_hop(self):
        n = 5
        with self.assertRaises(ValueError) as cm:
            pp.post_mask(
                np.zeros(n),
                np.ones(n, bool),
                0.25 * np.arange(n),
                0.85,
                0.65,
                None,
                0.5,
                hop_s=0.1,
            )
        self.assertIn("0.1 秒の等間隔", str(cm.exception))
        st = pp.PostStepper(0.85, 0.65, None, 0.5, hop_s=0.1)
        st.step(0.1, True, 0.0)
        with self.assertRaises(ValueError):
            st.step(0.1, True, 0.25)
        # cap_s は hop_s の整数倍
        self.assertEqual(
            pp.PostStepper(0.85, 0.65, 1.5, 0.5, hop_s=0.1).cap_n, 15
        )
        with self.assertRaises(ValueError):
            pp.PostStepper(0.85, 0.65, 0.25, 0.5, hop_s=0.1)
        for bad in (0, -0.1):
            with self.subTest(hop_s=bad), self.assertRaises(ValueError):
                pp.PostStepper(0.85, 0.65, hop_s=bad)

    def test_default_hop_unchanged(self):
        """I3: post_mask(hop_s=0.25) と PostStepper(hop_s=0.25) は既定と同じ。"""
        self.assertEqual(pp.HOP_S, 0.25)
        rng = np.random.default_rng(7)
        n = 4000
        prob = rng.random(n)
        valid = rng.random(n) > 0.05
        t = 0.25 * np.arange(n)
        for cfg in (
            (0.85, 0.65, None, 0.5),
            (0.7, 0.4, 1.5, 0.5),
            (0.6, 0.5, 2.5, None),
            (0.5, 0.5, None, None),
        ):
            with self.subTest(cfg=cfg):
                a = pp.post_mask(prob, valid, t, *cfg)
                b = pp.post_mask(prob, valid, t, *cfg, hop_s=0.25)
                self.assertEqual(a.tolist(), b.tolist())
                s1, s2 = pp.PostStepper(*cfg), pp.PostStepper(*cfg, hop_s=0.25)
                self.assertEqual(s1.cap_n, s2.cap_n)
                self.assertEqual(
                    [s1.step(prob[k], valid[k], t[k]) for k in range(n)],
                    [s2.step(prob[k], valid[k], t[k]) for k in range(n)],
                )


class LedHoldTest(unittest.TestCase):
    def last_green(self, hop_ms, hold_ms):
        st = led_rule.LedStepper(hold_ms=hold_ms)
        out = [st.step(hop_ms * k, int(k == 0)) for k in range(40)]
        greens = [hop_ms * k for k, v in enumerate(out) if v == led_rule.LED_GREEN]
        return greens[-1], out

    def test_hold_1900_keeps_green_two_seconds_at_100ms(self):
        last, out = self.last_green(100, 1900)
        self.assertEqual(last, 1900)  # 次の窓（2000 ms 後）で黄
        self.assertEqual(out[20], led_rule.LED_YELLOW)
        last, _ = self.last_green(250, 1750)
        self.assertEqual(last, 1750)
        self.assertEqual(led_rule.GREEN_HOLD_MS, 1750)

    def test_default_hold_unchanged(self):
        rng = np.random.default_rng(11)
        w = (250 * np.arange(3000)).tolist()
        pos = (rng.random(3000) < 0.1).astype(int).tolist()
        a, b = led_rule.LedStepper(), led_rule.LedStepper(hold_ms=1750)
        self.assertEqual(
            [a.step(x, p) for x, p in zip(w, pos)],
            [b.step(x, p) for x, p in zip(w, pos)],
        )


class DetectorDefaultTest(unittest.TestCase):
    """I3: Detector の既定と、明示の既定値が、乱数の確率の列で全部同じ。
    試しの変種では平均の後の値が後処理に渡り、戻り値の prob は平均の前。"""

    @classmethod
    def setUpClass(cls):
        cls.model = m4_infer.load_model(R63_MODEL)

    def run_seq(self, det, probs, hop_ms=250):
        it = iter(probs)
        det.features = lambda seg: (None, None)
        det.prob = lambda M: float(next(it))
        return [det.step(None, hop_ms * k)[:3] for k in range(len(probs))]

    def test_default_equals_explicit_default(self):
        probs = np.random.default_rng(3).random(3000)
        a = self.run_seq(m4_infer.Detector(self.model), probs)
        b = self.run_seq(
            m4_infer.Detector(
                self.model, hop_s=0.25, mean_n=1, led_hold_ms=1750
            ),
            probs,
        )
        self.assertEqual(a, b)
        self.assertTrue(any(r[1] for r in a))  # 陽性の窓を含む列
        self.assertEqual(m4_infer.HOP_S, 0.25)

    def test_real_features_default_equals_explicit_default(self):
        rng = np.random.default_rng(5)
        sig = rng.normal(0, 0.05, 16000 * 3).astype(np.float32)
        da = m4_infer.Detector(self.model, feat=True)
        db = m4_infer.Detector(
            self.model, feat=True, hop_s=0.25, mean_n=1, led_hold_ms=1750
        )
        for k in range(9):
            seg = sig[4000 * k : 4000 * k + 16000]
            ra, rb = da.step(seg, 250 * k), db.step(seg, 250 * k)
            self.assertEqual(ra[:3], rb[:3])
            self.assertEqual(ra[3].tolist(), rb[3].tolist())

    def test_trial_variant_matches_array_functions(self):
        probs = np.random.default_rng(9).random(2000)
        cfg = self.model["cfg"]
        for hop_ms, n in ((250, 1), (100, 2), (100, 3)):
            with self.subTest(hop_ms=hop_ms, n=n):
                det = m4_infer.Detector(
                    self.model,
                    hop_s=hop_ms / 1000,
                    mean_n=n,
                    led_hold_ms=2000 - hop_ms,
                )
                out = self.run_seq(det, probs, hop_ms)
                self.assertEqual([r[0] for r in out], probs.tolist())
                hop_s = hop_ms / 1000
                q = pp.causal_mean(probs, n)
                pos = pp.post_mask(
                    q,
                    np.ones(len(q), bool),
                    hop_s * np.arange(len(q)),
                    cfg["enter"],
                    cfg["exit"],
                    cfg["cap_s"],
                    cfg["refractory_s"],
                    hop_s=hop_s,
                )
                self.assertEqual([r[1] for r in out], pos.astype(int).tolist())
                st = led_rule.LedStepper(hold_ms=2000 - hop_ms)
                self.assertEqual(
                    [r[2] for r in out],
                    [st.step(hop_ms * k, int(p)) for k, p in enumerate(pos)],
                )
        with self.assertRaises(ValueError):
            m4_infer.Detector(self.model, mean_n=4)


if __name__ == "__main__":
    unittest.main()
