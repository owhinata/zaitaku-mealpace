"""m4_arch.py on synthetic arrays (no data/)."""

from __future__ import annotations
import importlib.util, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np

import compare, features, features_np, fixed_eval, m4_arch, m4_compare as mc
import m4_infer, train_eval

HAS_TORCH = importlib.util.find_spec("torch") is not None
CONFIG = fixed_eval.M4_CONFIG
EXPERIMENTAL = tuple(a for a in m4_arch.ARCHS if a != m4_arch.BASE)


def fake_model(arch, seed=0):
    rng = np.random.default_rng(seed)
    return compare.CnnModel(
        mean=rng.normal(0, 0.1, 40), std=1.0 + rng.random(40), pos_weight=1.0,
        params=m4_arch.random_params(arch, rng), sessions=("a",), n_fit_rows=1,
    )


def session(name, n=24, swallows=(2.0,), seed=0):
    rng = np.random.default_rng(seed)
    t = 0.25 * np.arange(n)
    X = rng.normal(0, 1, (n, 98, 40)).astype(np.float32)
    feats = features.WindowFeatures(session=name, t_start_s=t, X=X, valid=np.ones(n, bool))
    return train_eval.SessionData(
        name=name, feats=feats, swallows=list(swallows), t0_s=0.0,
        duration_s=float(t[-1] + 1.0), labels=train_eval.window_labels(t, list(swallows)),
    )


def _t4mm_before(params, M):
    """m4_arch.forward("t4mm") as it was before plan #63 step 5 moved it to
    features_np.t4mm_forward (kept here only to check the move)."""
    x = np.asarray(M, dtype=np.float32)[:, None, :, :]
    for k in range(3):
        x = features_np._conv3x3(
            x, params[f"conv{k + 1}.weight"], params[f"conv{k + 1}.bias"]
        )
        x = np.maximum(x, 0.0)
        if k < 2:
            x = features_np._maxpool2(x)
    x = features_np._conv3x3(
        features_np._maxpool2(x), params["conv4.weight"], params["conv4.bias"]
    )
    x = np.maximum(x, 0.0)
    x = x.mean(axis=3)
    g = np.concatenate((x.mean(axis=2), x.max(axis=2)), axis=1)
    z = g @ params["fc.weight"].T[:, 0] + params["fc.bias"][0]
    return 1.0 / (1.0 + np.exp(-z.astype(np.float64)))


class ShapeTest(unittest.TestCase):
    def test_shapes_and_counts(self):
        self.assertEqual(m4_arch.shapes("base"), m4_infer.CNN_SHAPES)
        self.assertEqual(
            {a: m4_arch.param_count(a) for a in m4_arch.ARCHS},
            {"base": 5921, "mm": 5953, "t4mm": 15201, "tcmm": 16257},
        )
        self.assertEqual(m4_arch.shapes("mm")["fc.weight"], (1, 64))
        self.assertEqual(m4_arch.shapes("tcmm")["tconv2.weight"], (32, 32, 5))
        self.assertIn("15201 parameters", m4_arch.describe("t4mm"))
        with self.assertRaises(ValueError):
            m4_arch.shapes("big")

    def test_base_forward_is_features_np(self):
        rng = np.random.default_rng(1)
        p = features_np.random_cnn(rng)
        Z = rng.normal(0, 1, (5, 98, 40)).astype(np.float32)
        np.testing.assert_array_equal(
            m4_arch.forward("base", p, Z), features_np.cnn_forward(p, Z)
        )

    def test_t4mm_shapes_are_the_device_shapes(self):
        """m4_infer.T4MM_SHAPES・features_np.t4mm_shapes() は shapes("t4mm") と
        名前・形・並びまで同じ（保存の鍵の順も変わらない）。"""
        want = m4_arch.shapes("t4mm")
        for got in (m4_infer.T4MM_SHAPES, features_np.t4mm_shapes()):
            self.assertEqual(list(got.items()), list(want.items()))
        p = features_np.random_t4mm(np.random.default_rng(0))
        self.assertEqual({k: v.shape for k, v in p.items()}, want)
        self.assertTrue(all(v.dtype == np.float32 for v in p.values()))

    def test_t4mm_forward_is_features_np_and_unchanged(self):
        """t4mm の forward は features_np.t4mm_forward を呼ぶ（実装は 1 つ）。値は
        移す前の m4_arch.forward（下の _t4mm_before）とビットまで同じ。"""
        for seed, B in ((4, 1), (5, 7), (6, 300)):
            rng = np.random.default_rng(seed)
            p = m4_arch.random_params("t4mm", rng)
            Z = rng.normal(0, 1, (B, 98, 40)).astype(np.float32)
            got = m4_arch.forward("t4mm", p, Z)
            np.testing.assert_array_equal(got, features_np.t4mm_forward(p, Z))
            np.testing.assert_array_equal(got, _t4mm_before(p, Z))

    def test_conv1d(self):
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, (2, 3, 11)).astype(np.float32)
        W = rng.normal(0, 1, (4, 3, 5)).astype(np.float32)
        b = rng.normal(0, 1, 4).astype(np.float32)
        for dil in (1, 2):
            p = dil * 2
            xp = np.pad(x, ((0, 0), (0, 0), (p, p)))
            want = np.zeros((2, 4, 11))
            for t in range(11):
                for k in range(5):
                    want[:, :, t] += np.einsum("oi,bi->bo", W[:, :, k], xp[:, :, t + dil * k])
            want += b[None, :, None]
            np.testing.assert_allclose(m4_arch._conv1d(x, W, b, dil), want, rtol=1e-5, atol=1e-5)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TorchTest(unittest.TestCase):
    def test_numpy_forward_matches_torch(self):
        torch = compare._torch_setup(0)
        rng = np.random.default_rng(3)
        Z = rng.normal(0, 1, (7, 98, 40)).astype(np.float32)
        for arch in m4_arch.ARCHS:
            with self.subTest(arch):
                net = m4_arch.make_net(torch, arch)
                sd = net.state_dict()
                self.assertEqual(
                    {k: tuple(v.shape) for k, v in sd.items()}, m4_arch.shapes(arch)
                )
                self.assertEqual(sum(v.numel() for v in sd.values()), m4_arch.param_count(arch))
                p = m4_arch.random_params(arch, rng)
                net.load_state_dict({k: torch.from_numpy(v) for k, v in p.items()})
                net.eval()
                with torch.no_grad():
                    want = torch.sigmoid(net(torch.from_numpy(Z))).numpy()
                np.testing.assert_allclose(m4_arch.forward(arch, p, Z), want, atol=1e-5)
                if arch == "t4mm":  # the device's forward itself (plan #63 step 5)
                    np.testing.assert_allclose(
                        features_np.t4mm_forward(p, Z), want, atol=1e-5
                    )

    def test_base_net_is_compare_net(self):
        torch = compare._torch_setup(0)
        a = m4_arch.make_net(torch, "base").state_dict()
        torch.manual_seed(0)
        b = compare._make_net(torch).state_dict()
        self.assertEqual(list(a), list(b))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]))

    def test_arch_fit_and_score(self):
        self.assertIs(m4_arch.arch_fit("base"), compare.cnn_fit)
        self.assertIs(m4_arch.arch_score("base"), compare.cnn_score)
        data = [session("a"), session("b", seed=1, swallows=(1.0, 3.5))]
        w = [np.ones(24), np.full(24, 3.0)]
        with mock.patch.object(compare, "CNN_EPOCHS", 1):
            m = m4_arch.arch_fit("tcmm")(data, "w", 0)
            mw = m4_arch.arch_fit("tcmm")(data, "w", 0, sample_weight=w)
            m2 = m4_arch.arch_fit("tcmm")(data, "w", 0)
        self.assertEqual({k: v.shape for k, v in m.params.items()}, m4_arch.shapes("tcmm"))
        for k in m.params:  # deterministic
            np.testing.assert_array_equal(m.params[k], m2.params[k])
        self.assertFalse(all(np.array_equal(m.params[k], mw.params[k]) for k in m.params))
        sc = m4_arch.arch_score("tcmm")(m, data[0])
        Z = ((data[0].feats.X - m.mean) / m.std).astype(np.float32)
        np.testing.assert_allclose(sc.prob, m4_arch.forward("tcmm", m.params, Z), atol=1e-12)


class ConfigTest(unittest.TestCase):
    def test_config_string(self):
        self.assertEqual(m4_arch.arch_config(CONFIG, "base"), CONFIG)
        c = m4_arch.arch_config(CONFIG, "t4mm")
        self.assertEqual(c, CONFIG + " arch=t4mm")
        self.assertEqual(m4_arch.split_config(c), (CONFIG, "t4mm"))
        self.assertEqual(m4_arch.split_config(CONFIG), (CONFIG, "base"))
        cfg = m4_arch.parse_config(c)
        self.assertEqual(cfg["arch"], "t4mm")
        self.assertEqual({k: v for k, v in cfg.items() if k != "arch"},
                         m4_infer.parse_config(CONFIG))
        for bad in (CONFIG + " arch=base", CONFIG + " arch=big", CONFIG + " arch="):
            with self.subTest(bad), self.assertRaises(ValueError):
                m4_arch.parse_config(bad)
        # the device path takes t4mm only (plan #63 step 5); mm and tcmm stay out
        for arch in EXPERIMENTAL:
            text = m4_arch.arch_config(CONFIG, arch)
            if arch in m4_infer.DEVICE_ARCHS:
                self.assertEqual(m4_infer.parse_config(text), cfg)
                continue
            with self.subTest(arch), self.assertRaises(ValueError):
                m4_infer.parse_config(text)


class SaveLoadTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_round_trip(self):
        rng = np.random.default_rng(5)
        X = rng.normal(0, 1, (300, 98, 40)).astype(np.float32)
        for arch in EXPERIMENTAL:
            with self.subTest(arch):
                models = {s: fake_model(arch, s) for s in (0, 1, 2)}
                out = self.tmp / f"{arch}.npz"
                cfg = m4_arch.arch_config(CONFIG, arch)
                m4_arch.save_model(out, cfg, models)
                m = m4_arch.load_model(out)
                self.assertEqual((m["config"], m["arch"]), (cfg, arch))
                self.assertEqual(m["cfg"], m4_infer.parse_config(CONFIG))
                want = np.mean([
                    m4_arch.forward(arch, models[s].params,
                                    ((X - models[s].mean) / models[s].std).astype(np.float32))
                    for s in (0, 1, 2)
                ], axis=0)
                np.testing.assert_allclose(m4_arch.model_prob(m, X), want, atol=1e-12)
                if arch in m4_infer.DEVICE_ARCHS:  # t4mm: the device path too
                    d = m4_infer.load_model(out)
                    np.testing.assert_array_equal(
                        m4_infer.model_prob(d, X), m4_arch.model_prob(m, X)
                    )
                    continue
                with self.assertRaises(ValueError):
                    m4_infer.load_model(out)  # not for the device path

    def test_base_file(self):
        models = {s: fake_model("base", s) for s in (0, 1, 2)}
        a, b = self.tmp / "a.npz", self.tmp / "b.npz"
        mc.save_model(a, CONFIG, models)
        m4_arch.save_model(b, CONFIG, models)
        ma, mb = m4_infer.load_model(a), m4_arch.load_model(b)
        self.assertEqual(mb["arch"], "base")
        self.assertEqual(ma["config"], mb["config"])
        self.assertEqual(ma["cfg"], mb["cfg"])
        self.assertEqual(set(ma["arrays"]), set(mb["arrays"]))
        for k in ma["arrays"]:
            np.testing.assert_array_equal(ma["arrays"][k], mb["arrays"][k])
        X = np.random.default_rng(6).normal(0, 1, (5, 98, 40)).astype(np.float32)
        np.testing.assert_array_equal(m4_arch.model_prob(mb, X), m4_infer.model_prob(ma, X))
        np.testing.assert_array_equal(m4_arch.model_prob(ma, X), m4_infer.model_prob(ma, X))

    def test_rejects_wrong_arrays(self):
        cfg = m4_arch.arch_config(CONFIG, "mm")
        good = m4_arch.model_arrays(cfg, {s: fake_model("mm", s) for s in (0, 1, 2)})
        m4_arch.check_arrays(good)
        bad = dict(good)
        bad["s0/fc.weight"] = np.zeros((1, 32), np.float32)  # base's head
        with self.assertRaises(SystemExit):
            m4_arch.check_arrays(bad)
        bad = dict(good)
        bad["s0/conv4.weight"] = np.zeros((32, 32, 3, 3), np.float32)
        with self.assertRaises(SystemExit):
            m4_arch.check_arrays(bad)
        bad = dict(good)
        bad["config"] = np.array(CONFIG + " arch=big")
        with self.assertRaises(SystemExit):
            m4_arch.check_arrays(bad)
        bad = dict(good)
        bad["s1/mean"] = good["s1/mean"].astype(np.float32)
        with self.assertRaises(SystemExit):
            m4_arch.check_arrays(bad)


if __name__ == "__main__":
    unittest.main()
