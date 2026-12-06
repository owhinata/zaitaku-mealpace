"""r63_train.py を合成データで確かめる（#63、docs/decisions/0053。test_m4_compare の道具を使う）。

実行: python -B -m unittest discover -s analysis -v
xiao-esp32s3 770a5ea の test_m4_variant.py から、取り込んだ経路（--arch・--extra・
--extra-weight・--studio-pos・--cv・--final-model・--test・--models）のテストを移し、
--extra のガードと、取り込んだ重みのファイル（analysis/models/m4-t4mm-4.npz）の照合を足した。
合成の data/raw は一時フォルダに作る。data/ は使わない。録音の中身は出さない。
"""

from __future__ import annotations
import contextlib, io, os, tempfile, unittest, wave
from pathlib import Path
from unittest import mock

import numpy as np

import compare, features, fixed_eval, m4_arch, m4_compare as mc
import m4_infer
import r63_train as rt
import split, studio, train_eval
from test_m4_compare import (
    build_raw,
    cnn_fit_random,
    fake_fit,
    fake_score,
    make_loader,
    production_ok,
)

EXTRA = fixed_eval.R63_TRAIN_EXTRA


class ConfigTest(unittest.TestCase):
    def test_config_is_m4_config(self):
        self.assertEqual(rt.variant_config(), fixed_eval.M4_CONFIG)
        self.assertEqual(
            m4_arch.arch_config(rt.variant_config(), "t4mm"), fixed_eval.R63_CONFIG
        )
        self.assertTrue(fixed_eval.m4_config_file_matches())
        self.assertTrue(fixed_eval.r63_file_matches())

    def test_check_inputs_refuses_dirty(self):
        with (
            mock.patch.object(train_eval, "git_dirty", return_value=True),
            mock.patch.object(train_eval, "_git", return_value="abc\n"),
        ):
            with self.assertRaises(SystemExit) as cm:
                rt.check_inputs(False)
            self.assertIn("--allow-dirty", str(cm.exception))
            notes = rt.check_inputs(True)
        self.assertTrue(any("--allow-dirty" in n for n in notes))
        for name in ("m4_config_file_matches", "r63_file_matches", "m4_lines_match"):
            with self.subTest(name), mock.patch.object(
                fixed_eval, name, return_value=False
            ):
                with self.assertRaises(SystemExit):
                    rt.check_inputs(True)

    def test_main_refuses_before_reading(self):
        err = io.StringIO()
        for argv in (
            ["x"],
            ["x", "--final-model", "m.npz"],  # base で --extra なし
            ["x", "--models", "m.npz"],
            ["x", "--models", "m.npz", "--test", "r", "--arch", "mm"],
            ["x", "--models", "m.npz", "--test", "r", "--cv"],
            ["x", "--cv", "--extra-weight", "3"],
            ["x", "--cv", "--extra", "d", "--extra-weight", "0"],
            ["x", "--cv", "--arch", "big"],
            ["x", "--cv", "--set", "mfe40f200"],  # --set は取り込んでいない
            ["x", "--cv", "--hum", "m.npz"],
            ["x", "--cv", "--studio-pos=-0.2:0.4"],
            ["x", "--cv", "--extra", "d", "--studio-pos", "0.4:0.2"],
            ["x", "--cv", "--extra", "d", "--studio-pos", "0.4"],
        ):
            with self.subTest(argv), contextlib.redirect_stderr(err):
                with mock.patch.object(rt, "check_inputs") as ci:
                    with self.assertRaises(SystemExit):
                        rt.main(argv)
                    ci.assert_not_called()


class ModelFileTest(unittest.TestCase):
    """取り込んだ候補の重み（0053 の R63-MODEL・R63-CONFIG）。"""

    def test_sha256_and_config(self):
        p = fixed_eval.r63_model_path()
        self.assertTrue(p.is_file())
        self.assertFalse(p.is_symlink())
        self.assertEqual(mc.sha256_of(p), fixed_eval.r63_model_sha256())
        m = m4_arch.load_model(p)
        self.assertEqual(m["config"], fixed_eval.R63_CONFIG)
        self.assertEqual(m["arch"], "t4mm")
        self.assertEqual(m["cfg"], m4_infer.parse_config(fixed_eval.M4_CONFIG))
        # 装置の経路（m4_infer）も t4mm を読み、同じ確率を出す（plan のステップ 5）
        d = m4_infer.load_model(p)
        self.assertEqual(d["config"], fixed_eval.R63_CONFIG)
        self.assertEqual(d["cfg"]["arch"], "t4mm")
        X = np.random.default_rng(0).normal(0, 1, (3, 98, 40)).astype(np.float32)
        prob = m4_arch.model_prob(m, X)
        self.assertEqual(prob.shape, (3,))
        np.testing.assert_array_equal(m4_infer.model_prob(d, X), prob)
        self.assertTrue(np.all((prob >= 0) & (prob <= 1)))


def write_rec(d: Path, seconds=3.0, seed=0):
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    x = (300 * rng.standard_normal(int(seconds * 16000))).astype("<i2")
    with wave.open(str(d / f"{d.name}.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(x.tobytes())
    (d / f"{d.name}.marks.csv").write_text(
        "sample,seconds,kind,probability,text\n16000,1.000,swallow,,\n",
        encoding="utf-8",
    )


class StudioGuardTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "raw"
        self.studio = self.root / "studio"
        for n in EXTRA:
            write_rec(self.studio / n)

    def test_ok_in_order(self):
        ps = rt.studio_dirs(self.root, EXTRA)
        self.assertEqual([p.name for p in ps], list(EXTRA))
        self.assertTrue(all(p.parent == self.studio for p in ps))

    def test_names_only(self):
        for bad in ("", ".", "..", "a/b", f"../studio/{EXTRA[0]}", f"{EXTRA[0]}@0:5"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                rt.studio_dirs(self.root, [bad])

    def test_missing_or_not_dir(self):
        with self.assertRaises(SystemExit):
            rt.studio_dirs(self.root, ["20261128-000000"])
        (self.studio / "file").write_text("x", encoding="utf-8")
        with self.assertRaises(SystemExit):
            rt.studio_dirs(self.root, ["file"])

    def test_symlinks_and_overlap(self):
        other = Path(self._tmp.name) / "elsewhere"
        write_rec(other / "r")
        (self.studio / "link").symlink_to(other / "r", target_is_directory=True)
        with self.assertRaises(SystemExit):
            rt.studio_dirs(self.root, ["link"])
        # 同じ名前を 2 回（実体が重なる）
        with self.assertRaises(SystemExit) as cm:
            rt.studio_dirs(self.root, [EXTRA[0], EXTRA[0]])
        self.assertIn("重なります", str(cm.exception))
        # 録音の中のリンク
        os.symlink(other / "r" / "r.wav", self.studio / EXTRA[1] / "x.wav")
        with self.assertRaises(SystemExit):
            rt.studio_dirs(self.root, [EXTRA[1]])

    def test_studio_dir_itself_is_a_link(self):
        root2 = Path(self._tmp.name) / "raw2"
        root2.mkdir()
        (root2 / "studio").symlink_to(self.studio, target_is_directory=True)
        with self.assertRaises(SystemExit):
            rt.studio_dirs(root2, [EXTRA[0]])
        with self.assertRaises(SystemExit):
            rt.studio_dirs(Path(self._tmp.name) / "none", [EXTRA[0]])

    def test_recording_specs(self):
        specs = rt.recording_specs(self.root, [f"{EXTRA[0]}@0:2", EXTRA[1]])
        self.assertEqual(specs[0].name, f"studio:{EXTRA[0]}@0:2")
        self.assertEqual(specs[1].name, f"studio:{EXTRA[1]}")
        extra_paths = rt.studio_dirs(self.root, EXTRA[:1])
        with self.assertRaises(SystemExit):
            rt.recording_specs(self.root, [EXTRA[0]], extra_paths)
        with self.assertRaises(SystemExit):
            rt.recording_specs(self.root, ["../x"])

    def test_split_skips_studio(self):
        self.assertIn("studio", split.SKIP_DIRS)
        self.assertIn("trial-throat", split.SKIP_DIRS)


class ListingWithStudioTest(unittest.TestCase):
    """data/raw/studio は学習側の一覧・検出器のセッションの一覧に入らない。"""

    def test_list_train_and_scan_root_skip_studio(self):
        import evaluate_detector

        with tempfile.TemporaryDirectory() as tmp:
            root = build_raw(Path(tmp))
            write_rec(root / "studio" / EXTRA[0])
            with (
                mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", None),
                mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None),
            ):
                L = mc.list_train(root)
            self.assertEqual(L.skipped, ["studio", "trial-throat"])
            self.assertNotIn("studio", L.train)
            # 評価側の窓の名前（meta.json が壊れている）を開かずに済むのは list_train
            # の締めのおかげ。scan_root は全部を読むので、ここでは studio だけの root で見る
            only = Path(tmp) / "only"
            only.mkdir()
            write_rec(only / "studio" / EXTRA[0])
            (only / "trial-throat").mkdir()
            self.assertEqual(evaluate_detector.scan_root(only), [])


class MainGuardTest(unittest.TestCase):
    """main は --extra の検査に当たると、録音を読む前に止まる。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.root = build_raw(cls.tmp)
        with (
            mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", None),
            mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None),
        ):
            cls.names = mc.list_train(cls.root).train

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def run_main(self, argv):
        out = io.StringIO()
        with (
            production_ok(self.names),
            mock.patch.object(rt, "check_inputs", return_value=["- commit: x"]),
            mock.patch.object(studio, "load", side_effect=AssertionError("read")),
            mock.patch.object(mc, "load_all", side_effect=AssertionError("read")),
            contextlib.redirect_stdout(out),
        ):
            rt.main(argv)

    def test_stops_on_wrong_extra(self):
        base = [str(self.root), "--cv", "--arch", "t4mm"]
        for extra in (list(EXTRA)[::-1], list(EXTRA)[:-1], list(EXTRA) + ["20261130-195042"], []):
            argv = base + [a for n in extra for a in ("--extra", n)]
            with self.subTest(extra), self.assertRaises(SystemExit) as cm:
                self.run_main(argv)
            self.assertNotEqual(cm.exception.code, 0)

    def test_stops_without_studio_dir(self):
        argv = [str(self.root), "--cv", "--arch", "t4mm"]
        argv += [a for n in EXTRA for a in ("--extra", n)]
        with self.assertRaises(SystemExit) as cm:
            self.run_main(argv)
        self.assertIn("data/raw/studio", str(cm.exception))


def fake_recording(name, n=40, swallows=(), false_t=(), dims=(98, 40), seed=0):
    rng = np.random.default_rng(seed)
    t = 0.25 * np.arange(n)
    X = rng.normal(0, 1, (n, *dims)).astype(np.float32)
    feats = features.WindowFeatures(
        session=name, t_start_s=t, X=X, valid=np.ones(n, bool)
    )
    d = train_eval.SessionData(
        name=name, feats=feats, swallows=list(swallows), t0_s=0.0,
        duration_s=float(t[-1] + 1.0) if n else 0.0,
        labels=train_eval.window_labels(t, list(swallows)),
    )
    spec = studio.Spec(Path(name), None, None)
    return studio.Recording(spec=spec, data=d, false_indications=list(false_t))


class ExtraTest(unittest.TestCase):
    def test_weighted_fit(self):
        calls = []

        def fit(data, where, seed, sample_weight=None):
            calls.append(None if sample_weight is None else [w.copy() for w in sample_weight])
            return "m"

        a = fake_recording("studio:a", n=5).data
        b = fake_recording("b", n=3).data
        self.assertIs(rt.weighted_fit(["studio:a"], 1.0, fit), fit)
        f = rt.weighted_fit(["studio:a"], 10.0, fit)
        f([b], "", 0)
        f([b, a], "", 0)
        self.assertIsNone(calls[0])
        np.testing.assert_array_equal(calls[1][0], np.ones(3))
        np.testing.assert_array_equal(calls[1][1], np.full(5, 10.0))

    def test_recording_metrics(self):
        cfg = m4_infer.parse_config(fixed_eval.M4_CONFIG)
        r = fake_recording("studio:r", n=40, false_t=[2.0])
        p = np.zeros(40)
        p[8:20] = 0.95  # centres 2.5 .. 5.25: one indication inside the touch
        p[30:33] = 0.9  # a second one outside
        m = rt.recording_metrics(p, r.data, r.false_indications, cfg)
        self.assertEqual(m["indications"], 2)
        self.assertAlmostEqual(m["frac_enter"], 15 / 40)
        c = r.data.feats.t_start_s + 0.5
        inside = (c >= 2.0) & (c < 9.0)
        self.assertEqual(m["n_in"], int(inside.sum()))
        self.assertAlmostEqual(m["median_in"], float(np.median(p[inside])))
        self.assertAlmostEqual(m["median_out"], float(np.median(p[~inside])))


class R63RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.root = build_raw(cls.tmp)
        with (
            mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", None),
            mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None),
        ):
            cls.names = mc.list_train(cls.root).train
        with production_ok(cls.names):
            cls.result = mc.run(
                cls.root,
                loader=make_loader(),
                trainer=mc.Trainer(fake_fit([]), fake_score),
            )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_cv_is_m4_run_c4(self):
        with production_ok(self.names):
            lines, rows = rt.cv(self.root, fake_fit([]), fake_score, make_loader())
        self.assertEqual(rows["fixed"].op, mc.Op("P2", enter=0.85, exit=0.65, refractory_s=0.5))
        self.assertEqual(rows["grid"].post, "P2")
        # the same ensemble as m4_compare.run's C4 (same fake trainings)
        want = mc.make_row("C4", "P2", self.result.scored["C4"], fixed=rows["fixed"].op)
        self.assertEqual(rows["fixed"].metrics, want.metrics)
        self.assertTrue(any("not a pass / fail number" in s for s in lines))

    def test_cv_with_extras_and_tests(self):
        calls = []
        ex = fake_recording("studio:h@0:10", dims=(2,))
        te = fake_recording("studio:h@10:", dims=(2,), false_t=[1.0])
        with production_ok(self.names):
            lines, rows = rt.cv(
                self.root, fake_fit(calls), fake_score, make_loader(),
                extras=[ex], tests=[te], extra_weight=10.0,
            )
            plain_lines, plain = rt.cv(
                self.root, fake_fit([]), fake_score, make_loader()
            )
        # every training has the extra recording, weighted; it is never scored
        # as a validation session
        self.assertTrue(calls)
        self.assertTrue(all("studio:h@0:10" in c[2] and c[1] for c in calls))
        self.assertNotIn("studio:h@0:10", rows["fixed"].per_session)
        self.assertEqual(set(rows["fixed"].per_session), set(plain["fixed"].per_session))
        text = "\n".join(lines)
        self.assertIn("loss weight 10", text)
        self.assertIn("mean of", text)
        self.assertEqual(sum(s.startswith("| fold ") for s in lines),
                         len(mc.outer_groups([mc._Name(n) for n in self.names])))
        self.assertNotIn("Test recordings", "\n".join(plain_lines))

    def test_final_with_extras(self):
        ex = fake_recording("studio:h", dims=(98, 40))
        out = self.tmp / "extra.npz"
        calls = []

        def fit(data, where, seed, sample_weight=None):
            calls.append(sample_weight is not None)
            return cnn_fit_random(data, where, seed, sample_weight)

        with production_ok(self.names):
            fl = rt.final(
                self.root, out, fit, compare.cnn_score,
                make_loader(dims=(98, 40)), extras=[ex], extra_weight=10.0,
            )
        self.assertEqual(calls, [True, True, True])
        m = m4_infer.load_model(out)
        self.assertEqual(m["config"], fixed_eval.M4_CONFIG)
        self.assertTrue(any("extra training recordings: studio:h" in s for s in fl))
        self.assertFalse(any("R63-MODEL" in s for s in fl))  # base は R63 の構成ではない
        with self.assertRaises(SystemExit):
            rt.final(self.root, self.tmp / "x.npz")  # base で --extra なし

    def test_cv_with_arch_and_studio_pos(self):
        ex = fake_recording("studio:h@0:10", dims=(2,), swallows=[3.0])
        with production_ok(self.names):
            lines, rows = rt.cv(
                self.root, fake_fit([]), fake_score, make_loader(),
                extras=[ex], arch="t4mm", studio_pos=(-0.25, 0.25),
            )
            base_lines, base_rows = rt.cv(
                self.root, fake_fit([]), fake_score, make_loader(),
                extras=[ex], studio_pos=studio.DEFAULT_POS_S,
            )
        text = "\n".join(lines)
        self.assertIn(f"- network: {m4_arch.describe('t4mm')}", text)
        self.assertIn("centre in [t - 0.25, t + 0.25] of each swallow (--studio-pos)", text)
        self.assertNotIn("network", "\n".join(base_lines))
        self.assertNotIn("--studio-pos", "\n".join(base_lines))
        self.assertEqual(rows["fixed"].metrics, base_rows["fixed"].metrics)

    def test_fit_score_of_arch(self):
        self.assertEqual(rt._fit_score("base", None, None), (None, None))
        f, s = rt._fit_score("mm", None, None)
        self.assertTrue(callable(f) and callable(s))
        self.assertEqual(rt._fit_score("mm", "F", "S"), ("F", "S"))

    def test_final_with_arch(self):
        for arch in ("tcmm", "t4mm"):
            with self.subTest(arch):
                out = self.tmp / f"arch-{arch}.npz"
                calls = []

                def fit(data, where, seed, sample_weight=None):
                    calls.append(sample_weight is not None)
                    rng = np.random.default_rng(seed)
                    return compare.CnnModel(
                        mean=rng.normal(0, 0.1, 40), std=1.0 + rng.random(40),
                        pos_weight=1.0, params=m4_arch.random_params(arch, rng),
                        sessions=tuple(d.name for d in data),
                        n_fit_rows=sum(mc.fit_rows(d) for d in data),
                    )

                ex = fake_recording("studio:h", dims=(98, 40), swallows=[2.0])
                with production_ok(self.names):
                    fl = rt.final(
                        self.root, out, fit, None, make_loader(dims=(98, 40)),
                        extras=[ex], extra_weight=10.0, arch=arch,
                    )
                    with self.assertRaises(SystemExit):  # refuses an existing file
                        rt.final(self.root, out, fit, None,
                                 make_loader(dims=(98, 40)), arch=arch)
                self.assertEqual(calls, [True, True, True])
                m = m4_arch.load_model(out)
                self.assertEqual(m["arch"], arch)
                self.assertEqual(m["config"], fixed_eval.M4_CONFIG + f" arch={arch}")
                if arch in m4_infer.DEVICE_ARCHS:  # t4mm（plan #63 のステップ 5）
                    self.assertEqual(m4_infer.load_model(out)["config"], m["config"])
                else:
                    with self.assertRaises(ValueError):
                        m4_infer.load_model(out)
                self.assertTrue(any(s.startswith("- model: path=") for s in fl))
                self.assertIn(f"- network: {m4_arch.describe(arch)}", fl)
                if arch == "t4mm":
                    # R63 の構成: 0053 の sha256 との照合の行（乱数の重みなので違う）
                    self.assertIn("- R63-MODEL sha256 (0053): different", fl)
                lines = rt.score_models([out], [])
                self.assertEqual(lines[0], "## Test recordings")


if __name__ == "__main__":
    unittest.main()
