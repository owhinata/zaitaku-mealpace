"""fixed_eval.py の M3・M4 の一覧と検査を確かめる（plan #46 F1〜F5、0037）。

実行: python -m unittest discover -s analysis -v
合成の名前だけを使う。data/ は使わない。読むファイルはリポジトリの
docs/decisions/ の 0034 と 0037 だけ（本文の行の照合）。印は一時フォルダに置く。
M4_EXPECTED_TRAIN・M4_EXPECTED_EVAL は mock.patch.object で差し替える。実物の
M4_EXPECTED_TRAIN は 2026-10-28 に、M4_EXPECTED_EVAL は 2026-11-01 に名前が入ったので、
合成の名前の検査は None に差し替えて動かし、実物の照合（test_real_0037_matches）だけ
実物の値で動かす。
R63（#63、0053）の行の照合と assert_r63_train も確かめる（F7・F8。0053 も読む）。
"""

from __future__ import annotations
import tempfile, unittest
from pathlib import Path
from unittest import mock

import fixed_eval

M3_21 = fixed_eval.EXPECTED_TRAIN + fixed_eval.EXPECTED_EVAL
REAL_TRAIN = fixed_eval.M4_EXPECTED_TRAIN  # 実物（0037 の M4-TRAIN）
REAL_EVAL = fixed_eval.M4_EXPECTED_EVAL  # 実物（0037 の M4-EVAL）
MEAL_TRAIN = (
    "20261025-120000_self_meal",
    "20261027-190000_self_meal",
    "20261028-123000_self_meal",
)
EVAL_3 = (
    "20261101-120000_self_meal",
    "20261101-190000_self_meal",
    "20261031-120000_self_meal",
)


def _decision_lines(rel: str, prefix: str) -> list:
    """final_eval.check_decision と同じ読み方で、prefix で始まる行を並べる。"""
    text = (fixed_eval.REPO_ROOT / rel).read_text(encoding="utf-8")
    return [
        s.strip() for s in text.splitlines() if s.strip().startswith(prefix)
    ]


class F1M3Lists(unittest.TestCase):
    def test_m3_constants_match_0034(self):
        got = _decision_lines(fixed_eval.DECISION, "FINAL-")
        self.assertIn(
            "FINAL-TRAIN: " + " ".join(fixed_eval.EXPECTED_TRAIN), got
        )
        self.assertIn("FINAL-EVAL: " + " ".join(fixed_eval.EXPECTED_EVAL), got)
        self.assertEqual(len(fixed_eval.EXPECTED_TRAIN), 14)
        self.assertEqual(len(fixed_eval.EXPECTED_EVAL), 7)

    def test_m4_train_m3_is_21(self):
        self.assertEqual(len(fixed_eval.M4_TRAIN_M3), 21)
        self.assertEqual(len(set(fixed_eval.M4_TRAIN_M3)), 21)
        self.assertTrue(
            set(fixed_eval.EXPECTED_EVAL) <= set(fixed_eval.M4_TRAIN_M3)
        )


class F2AssertM4Train(unittest.TestCase):
    def setUp(self):
        # 実物の M4_EXPECTED_TRAIN には 2026-10-28 に、M4_EXPECTED_EVAL には 2026-11-01 に
        # 名前が入った。合成の名前のテストは一覧の固定の前の状態（None）で動かす
        p = mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", None)
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None)
        q.start()
        self.addCleanup(q.stop)

    def test_passes_21_plus_meal_before_cutoff(self):
        fixed_eval.assert_m4_train(M3_21 + MEAL_TRAIN)
        fixed_eval.assert_m4_train(M3_21)

    def test_stops_after_cutoff(self):
        for late in (
            "20261029-000000_self_meal",
            "20261101-120000_self_meal",
        ):
            with self.subTest(late=late):
                with self.assertRaises(SystemExit) as cm:
                    fixed_eval.assert_m4_train(M3_21 + MEAL_TRAIN + (late,))
                self.assertIn(late, str(cm.exception))

    def test_stops_on_m4_eval_name(self):
        # 締めより前の日付でも、M4-EVAL の名前なら止まる
        ev = ("20261028-200000_self_meal",)
        with mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", ev):
            with self.assertRaises(SystemExit) as cm:
                fixed_eval.assert_m4_train(M3_21 + ev)
        self.assertIn("M4-EVAL", str(cm.exception))

    def test_stops_when_m3_21_missing(self):
        for drop in (
            fixed_eval.EXPECTED_TRAIN[0],
            fixed_eval.EXPECTED_EVAL[-1],
        ):
            with self.subTest(drop=drop):
                names = tuple(n for n in M3_21 if n != drop) + MEAL_TRAIN
                with self.assertRaises(SystemExit) as cm:
                    fixed_eval.assert_m4_train(names)
                self.assertIn(drop, str(cm.exception))

    def test_expected_list(self):
        want = M3_21 + MEAL_TRAIN
        with mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", want):
            fixed_eval.assert_m4_train(tuple(reversed(want)))  # 順は問わない
            for names in (M3_21 + MEAL_TRAIN[:2], want + ("20261026-1_x",)):
                with self.subTest(n=len(names)):
                    with self.assertRaises(SystemExit) as cm:
                        fixed_eval.assert_m4_train(names)
                    self.assertIn("M4-TRAIN", str(cm.exception))

    def test_stops_on_name_without_date(self):
        with self.assertRaises(SystemExit):
            fixed_eval.assert_m4_train(M3_21 + ("self_meal",))


class F3AssertM4Eval(unittest.TestCase):
    def test_stops_when_list_is_none(self):
        # 実物には 2026-11-01 に名前が入った。追記の前の状態（None）で止まることを確かめる
        with mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None):
            with self.assertRaises(SystemExit) as cm:
                fixed_eval.assert_m4_eval(EVAL_3)
        self.assertIn("M4-EVAL", str(cm.exception))

    def test_passes_three_or_more(self):
        one_day = (
            "20261030-080000_self_meal",
            "20261030-120000_self_meal",
            "20261030-190000_self_meal",
        )
        edges = (
            "20261029-000000_self_meal",
            "20261030-120000_self_meal",
            "20261101-235959_self_meal",
        )
        for names in (EVAL_3, one_day, edges):  # 2 日・1 日・窓の両端
            with self.subTest(names=names):
                with mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", names):
                    fixed_eval.assert_m4_eval(tuple(reversed(names)))

    def test_stops_on_mismatch(self):
        with mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", EVAL_3):
            for names in (EVAL_3[:2], EVAL_3 + ("20261031-120000_self_meal",)):
                with self.subTest(n=len(names)):
                    with self.assertRaises(SystemExit) as cm:
                        fixed_eval.assert_m4_eval(names)
                    self.assertIn("一致しません", str(cm.exception))

    def test_stops_outside_window(self):
        for out in (
            "20261028-235959_self_meal",  # 窓の初日（10/29）の前日
            "20261102-000000_self_meal",  # 打ち切り（11/1）の翌日
        ):
            names = EVAL_3[:2] + (out,)
            with self.subTest(out=out):
                with mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", names):
                    with self.assertRaises(SystemExit) as cm:
                        fixed_eval.assert_m4_eval(names)
                self.assertIn(out, str(cm.exception))

    def test_stops_under_three(self):
        names = EVAL_3[:2]
        with mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", names):
            with self.assertRaises(SystemExit) as cm:
                fixed_eval.assert_m4_eval(names)
        self.assertIn("3 本以上", str(cm.exception))


SYNTH_0037 = """# 0037 合成

本文の `M4-` の説明の行は、行頭が M4- ではないので数えない。

```
M4-EVAL-WINDOW: from=2026-10-29 to=2026-11-01
M4-TRAIN-CUTOFF: 2026-10-28
M4-TRAIN: （学習用の記録の締めの後に追記）
M4-EVAL: （評価用の記録の打ち切りと採否の後に追記）
```
"""


class F4M4LinesMatch(unittest.TestCase):
    def setUp(self):
        # 実物の M4_EXPECTED_TRAIN には 2026-10-28 に、M4_EXPECTED_EVAL には 2026-11-01 に
        # 名前が入った。合成の名前のテストは一覧の固定の前の状態（None）で動かす
        p = mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", None)
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None)
        q.start()
        self.addCleanup(q.stop)

    def test_synthetic_match(self):
        self.assertTrue(fixed_eval.m4_lines_match(SYNTH_0037))

    def test_synthetic_one_char_off(self):
        for old, new in (
            ("to=2026-11-01", "to=2026-11-02"),
            ("CUTOFF: 2026-10-28", "CUTOFF: 2026-10-29"),
            ("締めの後に追記", "締めの後で追記"),
        ):
            with self.subTest(new=new):
                text = SYNTH_0037.replace(old, new)
                self.assertNotEqual(text, SYNTH_0037)
                self.assertFalse(fixed_eval.m4_lines_match(text))

    def test_missing_or_extra_line(self):
        self.assertFalse(
            fixed_eval.m4_lines_match(
                SYNTH_0037.replace("M4-TRAIN-CUTOFF: 2026-10-28\n", "")
            )
        )
        self.assertFalse(fixed_eval.m4_lines_match(SYNTH_0037 + "M4-NOTE: x\n"))

    def test_lists_filled(self):
        train = M3_21 + MEAL_TRAIN
        text = SYNTH_0037.replace(
            fixed_eval.M4_TRAIN_PENDING, " ".join(train)
        ).replace(fixed_eval.M4_EVAL_PENDING, " ".join(EVAL_3))
        with (
            mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", train),
            mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", EVAL_3),
        ):
            self.assertTrue(fixed_eval.m4_lines_match(text))
            self.assertFalse(fixed_eval.m4_lines_match(SYNTH_0037))
        self.assertFalse(fixed_eval.m4_lines_match(text))

    def test_real_0037_matches(self):
        text = (fixed_eval.REPO_ROOT / fixed_eval.M4_DECISION).read_text(
            encoding="utf-8"
        )
        with (
            mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", REAL_TRAIN),
            mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", REAL_EVAL),
        ):
            self.assertTrue(fixed_eval.m4_lines_match(text))
            self.assertEqual(
                _decision_lines(fixed_eval.M4_DECISION, "M4-"),
                fixed_eval.m4_expected_lines(),
            )
            # 2026-10-28 の固定: M3 の 21 本と学習用 meal 5 本
            self.assertEqual(len(REAL_TRAIN), 26)
            # 2026-11-01 の固定: 評価用 meal 4 本（窓 10/29〜11/1 の中、学習側と重ならない）
            self.assertEqual(len(REAL_EVAL), 4)
            self.assertFalse(set(REAL_EVAL) & set(REAL_TRAIN))
            fixed_eval.assert_m4_eval(REAL_EVAL)
            fixed_eval.assert_m4_train(REAL_TRAIN)
            self.assertEqual(REAL_TRAIN[:21], M3_21)
            self.assertTrue(
                all(n.endswith("_self_meal") for n in REAL_TRAIN[21:])
            )
            self.assertTrue(
                all(n[:8] <= fixed_eval.M4_TRAIN_CUTOFF for n in REAL_TRAIN)
            )


CONFIG = (
    "set=mfe40 classifier=cnn seeds=0 hard_negative=none post=hyst "
    "threshold=- enter=0.95 exit=0.85 cap_s=2.0 refractory_s=none"
)
SYNTH_0038 = """# 0038 合成

```
M4-CONFIG: {config}
M4-MODEL: {model}
```
"""


class F6M4Config(unittest.TestCase):
    def setUp(self):
        # 実物の M4_EXPECTED_TRAIN には 2026-10-28 に、M4_EXPECTED_EVAL には 2026-11-01 に
        # 名前が入った。合成の名前のテストは一覧の固定の前の状態（None）で動かす
        p = mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", None)
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None)
        q.start()
        self.addCleanup(q.stop)
        # 実物の M4_CONFIG には 2026-10-28 に 0038 の値が入った。合成の値のテストは
        # 0038 を書く前の状態（None）から動かす
        q = mock.patch.object(fixed_eval, "M4_CONFIG", None)
        q.start()
        self.addCleanup(q.stop)
        # 実物の M4_MODEL には 2026-10-29 に 0038 の値（ステップ 3）が入った。
        # 合成の値のテストは同じく None から動かす
        r = mock.patch.object(fixed_eval, "M4_MODEL", None)
        r.start()
        self.addCleanup(r.stop)

    """plan #45 の 9・12 節: 0038 の機械が読む行の定数と照合。"""

    def test_none_expected_lines(self):
        self.assertIsNone(fixed_eval.M4_CONFIG)
        self.assertIsNone(fixed_eval.M4_MODEL)
        self.assertEqual(
            fixed_eval.m4_config_expected_lines(),
            [
                "M4-CONFIG: （ステップ 2 で追記）",
                "M4-MODEL: （ステップ 3 で追記）",
            ],
        )
        text = SYNTH_0038.format(
            config=fixed_eval.M4_CONFIG_PENDING,
            model=fixed_eval.M4_MODEL_PENDING,
        )
        self.assertTrue(fixed_eval.m4_config_lines_match(text))

    def test_config_filled(self):
        text = SYNTH_0038.format(
            config=CONFIG, model=fixed_eval.M4_MODEL_PENDING
        )
        self.assertFalse(fixed_eval.m4_config_lines_match(text))
        with mock.patch.object(fixed_eval, "M4_CONFIG", CONFIG):
            self.assertTrue(fixed_eval.m4_config_lines_match(text))
            self.assertFalse(
                fixed_eval.m4_config_lines_match(
                    text.replace("enter=0.95", "enter=0.90")
                )
            )
            self.assertFalse(
                fixed_eval.m4_config_lines_match(text + "M4-CONFIG: x\n")
            )
        model = "path=analysis/models/m4-0038.npz sha256=" + "0" * 64
        text2 = SYNTH_0038.format(config=CONFIG, model=model)
        with (
            mock.patch.object(fixed_eval, "M4_CONFIG", CONFIG),
            mock.patch.object(fixed_eval, "M4_MODEL", model),
        ):
            self.assertTrue(fixed_eval.m4_config_lines_match(text2))
            self.assertFalse(fixed_eval.m4_config_lines_match(text))

    def test_0037_lines_are_not_config_lines(self):
        # 0037 の M4- の行は 0038 の照合に入らない（逆も）
        self.assertTrue(fixed_eval.m4_lines_match(SYNTH_0037))
        both = SYNTH_0037 + SYNTH_0038.format(
            config=fixed_eval.M4_CONFIG_PENDING,
            model=fixed_eval.M4_MODEL_PENDING,
        )
        self.assertTrue(fixed_eval.m4_config_lines_match(both))
        self.assertFalse(fixed_eval.m4_lines_match(both))

    def test_file_matches(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with mock.patch.object(fixed_eval, "REPO_ROOT", root):
                self.assertFalse(fixed_eval.m4_config_file_matches())
                p = root / fixed_eval.M4_CONFIG_DECISION
                p.parent.mkdir(parents=True)
                p.write_text(
                    SYNTH_0038.format(
                        config=CONFIG, model=fixed_eval.M4_MODEL_PENDING
                    ),
                    encoding="utf-8",
                )
                self.assertFalse(fixed_eval.m4_config_file_matches())
                with mock.patch.object(fixed_eval, "M4_CONFIG", CONFIG):
                    self.assertTrue(fixed_eval.m4_config_file_matches())


class F5M3CheckUnchanged(unittest.TestCase):
    def test_m3_eval_still_stops_m3_path(self):
        with self.assertRaises(SystemExit) as cm:
            fixed_eval.assert_fixed_eval_not_in(fixed_eval.M4_TRAIN_M3)
        for n in fixed_eval.EXPECTED_EVAL:
            self.assertIn(n, str(cm.exception))
        fixed_eval.assert_fixed_eval_not_in(fixed_eval.EXPECTED_TRAIN)

    def test_m4_marker_note(self):
        # 印のパスは一時フォルダで確かめる（リポジトリの docs/log/ は使わない）
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with mock.patch.object(fixed_eval, "REPO_ROOT", root):
                self.assertIsNone(fixed_eval.m4_marker_note())
                self.assertIsNone(fixed_eval.marker_note())
                p = root / fixed_eval.M4_MARKER
                p.parent.mkdir(parents=True)
                p.write_text("x\n", encoding="utf-8")
                self.assertIn(fixed_eval.M4_MARKER, fixed_eval.m4_marker_note())
                self.assertIsNone(fixed_eval.marker_note())  # M3 の印とは別


SYNTH_0053 = """# 0053 合成

- `R63-TRAIN-EXTRA` の説明の行（- で始まるので照合に入らない）

```
R63-TRAIN-BASE: M4-TRAIN
R63-TRAIN-EXTRA: {extra}
R63-TRAIN-CUTOFF: 2026-11-30
```

```
R63-CONFIG: {config}
R63-MODEL: {model}
R63-POST: {post}
```

```
R63-EVAL-WINDOW: {window}
R63-EVAL: {ev}
R63-EVAL-PROC: {proc}
```
"""


def synth_0053(**kw) -> str:
    v = {
        "extra": " ".join(fixed_eval.R63_TRAIN_EXTRA),
        "config": fixed_eval.R63_CONFIG,
        "model": fixed_eval.R63_MODEL,
        "post": fixed_eval.R63_POST,
    }
    # 評価側の 3 行は、定数のいまの状態（埋めた値か仮の文）に合わせる
    for key, line in zip(("window", "ev", "proc"), fixed_eval.r63_expected_lines()[-3:]):
        v[key] = line.split(": ", 1)[1]
    v.update(kw)
    return SYNTH_0053.format(**v)


class F7R63Lines(unittest.TestCase):
    """0053 の R63- の行と R63_* の定数（#63）。M4 の照合とは混ざらない。"""

    def test_real_0053_matches(self):
        self.assertTrue(fixed_eval.r63_file_matches())
        self.assertEqual(
            _decision_lines(fixed_eval.R63_DECISION, "R63-"),
            fixed_eval.r63_expected_lines(),
        )
        # 採点の手順はステップ 7 で入れた。期間は 0055 の 6 で仮の文に戻した（from の日と
        # 時刻は着けた water の後にメインが埋める）。評価側の名前はまだ仮の文（ステップ 8）
        self.assertEqual(fixed_eval.R63_EVAL_FROM, "20261207")
        self.assertEqual(fixed_eval.R63_EVAL_FROM_TIME, "18:40")
        self.assertEqual(fixed_eval.R63_EVAL_TZ, "+09:00")
        self.assertEqual(fixed_eval.R63_EVAL_TO, "20261210")
        self.assertIn(
            "R63-EVAL-WINDOW: from=2026-12-07T18:40+09:00 to=2026-12-10",
            _decision_lines(fixed_eval.R63_DECISION, "R63-EVAL-WINDOW"),
        )
        # 評価側は 12/7 の採否で決まった（1 本）
        self.assertEqual(fixed_eval.R63_EXPECTED_EVAL, ("20261207-191734_self_meal",))
        self.assertEqual(
            fixed_eval.R63_EVAL_PROC,
            "range=o-start windows=start>=o-start device-agree=poststepper,ledstepper"
            " breakdown=classify_run,cough_linked,fn_near3s,run_length feat=unused"
            " prob-breakdown=none",
        )

    def test_constants(self):
        self.assertEqual(len(fixed_eval.R63_TRAIN_EXTRA), 6)
        self.assertEqual(len(set(fixed_eval.R63_TRAIN_EXTRA)), 6)
        self.assertTrue(
            all(
                n[:8] <= fixed_eval.R63_TRAIN_CUTOFF
                for n in fixed_eval.R63_TRAIN_EXTRA
            )
        )
        # R63-CONFIG は M4-CONFIG に arch=t4mm を足したもの
        self.assertEqual(
            fixed_eval.R63_CONFIG, fixed_eval.M4_CONFIG + " arch=t4mm"
        )
        self.assertEqual(
            fixed_eval.r63_model_path(),
            fixed_eval.REPO_ROOT / "analysis/models/m4-t4mm-4.npz",
        )
        self.assertEqual(len(fixed_eval.r63_model_sha256()), 64)
        self.assertEqual(fixed_eval.R63_MARKER, "docs/log/r63-final-63.txt")

    def test_synthetic_match_and_one_char_off(self):
        self.assertTrue(fixed_eval.r63_lines_match(synth_0053()))
        for kw in (
            {"extra": " ".join(sorted(fixed_eval.R63_TRAIN_EXTRA))},  # 並びが違う
            {"config": fixed_eval.R63_CONFIG.replace("enter=0.85", "enter=0.95")},
            {"model": fixed_eval.R63_MODEL[:-1] + "0"},
            {"window": "from=2026-12-09 to=2026-12-10"},  # 初日が 1 日違う
        ):
            with self.subTest(kw):
                self.assertFalse(fixed_eval.r63_lines_match(synth_0053(**kw)))
        self.assertFalse(
            fixed_eval.r63_lines_match(synth_0053() + "R63-EVAL: x\n")
        )

    def test_eval_lines_filled(self):
        text = synth_0053(
            window="from=2026-12-08T18:40+09:00 to=2026-12-10",
            ev="20261208-190000_self_meal",
            proc="range=o-start",
        )
        self.assertFalse(fixed_eval.r63_lines_match(text))
        with (
            mock.patch.object(fixed_eval, "R63_EVAL_FROM", "20261208"),
            mock.patch.object(fixed_eval, "R63_EVAL_FROM_TIME", "18:40"),
            mock.patch.object(fixed_eval, "R63_EVAL_TO", "20261210"),
            mock.patch.object(
                fixed_eval, "R63_EXPECTED_EVAL", ("20261208-190000_self_meal",)
            ),
            mock.patch.object(fixed_eval, "R63_EVAL_PROC", "range=o-start"),
        ):
            self.assertTrue(fixed_eval.r63_lines_match(text))
            self.assertFalse(
                fixed_eval.r63_lines_match(
                    synth_0053(window=fixed_eval.R63_EVAL_WINDOW_PENDING)
                )
            )

    def test_m4_and_r63_lines_do_not_mix(self):
        # 0053 の R63- の行は 0037・0038 の照合に入らない（逆も）
        both = SYNTH_0037 + synth_0053()
        self.assertTrue(fixed_eval.r63_lines_match(both))
        with (
            mock.patch.object(fixed_eval, "M4_EXPECTED_TRAIN", None),
            mock.patch.object(fixed_eval, "M4_EXPECTED_EVAL", None),
        ):
            self.assertTrue(fixed_eval.m4_lines_match(both))
        self.assertEqual(
            fixed_eval.m4_config_lines_match(synth_0053()),
            fixed_eval.m4_config_lines_match(""),
        )

    def test_file_matches(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with mock.patch.object(fixed_eval, "REPO_ROOT", root):
                self.assertFalse(fixed_eval.r63_file_matches())
                p = root / fixed_eval.R63_DECISION
                p.parent.mkdir(parents=True)
                p.write_text(synth_0053(), encoding="utf-8")
                self.assertTrue(fixed_eval.r63_file_matches())
                p.write_text(synth_0053(proc="x"), encoding="utf-8")
                self.assertFalse(fixed_eval.r63_file_matches())


class F8AssertR63Train(unittest.TestCase):
    TRAIN = M3_21 + MEAL_TRAIN

    def test_passes_with_the_extra_in_order(self):
        fixed_eval.assert_r63_train(self.TRAIN, fixed_eval.R63_TRAIN_EXTRA)

    def test_stops_on_other_extra(self):
        x = list(fixed_eval.R63_TRAIN_EXTRA)
        for bad in (
            x[::-1],  # 並びが違う
            x[:-1],  # 足りない
            x + ["20261130-195042"],  # 締めより後に録った・R63 に入らない録音
            x[:-1] + ["20261201-134448"],
            [],
        ):
            with self.subTest(bad), self.assertRaises(SystemExit):
                fixed_eval.assert_r63_train(self.TRAIN, bad)

    def test_stops_after_cutoff_or_on_eval_names(self):
        x = fixed_eval.R63_TRAIN_EXTRA
        with self.assertRaises(SystemExit):
            fixed_eval.assert_r63_train(
                self.TRAIN + ("20261201-120000_self_meal",), x
            )
        with self.assertRaises(SystemExit):
            fixed_eval.assert_r63_train(self.TRAIN + REAL_EVAL[:1], x)
        with (
            mock.patch.object(fixed_eval, "R63_TRAIN_CUTOFF", "20261231"),
            mock.patch.object(fixed_eval, "R63_EVAL_FROM", None),
            mock.patch.object(
                fixed_eval, "R63_EXPECTED_EVAL", ("20261208-190000_self_meal",)
            ),
        ):
            with self.assertRaises(SystemExit) as cm:
                fixed_eval.assert_r63_train(
                    self.TRAIN + ("20261208-190000_self_meal",), x
                )
            self.assertIn("R63-EVAL", str(cm.exception))
            with mock.patch.object(fixed_eval, "R63_EVAL_FROM", "20261208"):
                with self.assertRaises(SystemExit):
                    fixed_eval.assert_r63_train(
                        self.TRAIN + ("20261209-190000_self_meal",), x
                    )
            # 窓が未定（None）の間は窓の検査を当てない（0037 の未定の間と同じ）
            fixed_eval.assert_r63_train(
                self.TRAIN + ("20261209-190000_self_meal",), x
            )

    def test_m4_constants_unchanged(self):
        self.assertEqual(fixed_eval.M4_TRAIN_CUTOFF, "20261028")
        self.assertEqual(len(fixed_eval.M4_EXPECTED_TRAIN), 26)
        self.assertEqual(len(fixed_eval.M4_EXPECTED_EVAL), 4)
        self.assertTrue(fixed_eval.m4_config_file_matches())


class F9R63PostAndPeriod(unittest.TestCase):
    """0055 の 6: 0053 の R63-POST の行と、時刻で始まる期間（R63-EVAL-WINDOW）。"""

    def period(self, frm="20261207", time="18:40", to="20261210"):
        return (
            mock.patch.object(fixed_eval, "R63_EVAL_FROM", frm),
            mock.patch.object(fixed_eval, "R63_EVAL_FROM_TIME", time),
            mock.patch.object(fixed_eval, "R63_EVAL_TO", to),
        )

    def test_post_line_and_values(self):
        line = "R63-POST: variant=h100m3 hop_ms=100 mean=causal mean_n=3 led_hold_ms=1900"
        self.assertIn(line, _decision_lines(fixed_eval.R63_DECISION, "R63-POST"))
        self.assertEqual(
            _decision_lines(fixed_eval.R63_DECISION, "R63-POST"), [line]
        )
        self.assertEqual("R63-POST: " + fixed_eval.R63_POST, line)
        # R63-MODEL の次
        lines = fixed_eval.r63_expected_lines()
        i = lines.index(line)
        self.assertTrue(lines[i - 1].startswith("R63-MODEL: "))
        self.assertTrue(lines[i + 1].startswith("R63-EVAL-WINDOW: "))
        self.assertEqual(
            fixed_eval.r63_post(),
            {"variant": "h100m3", "hop_ms": 100, "mean": "causal", "mean_n": 3,
             "led_hold_ms": 1900},
        )
        for k in ("hop_ms", "mean_n", "led_hold_ms"):
            self.assertIs(type(fixed_eval.r63_post()[k]), int)
        # 1 字違いの R63-POST は照合を通らない
        self.assertFalse(
            fixed_eval.r63_lines_match(
                synth_0053(post=fixed_eval.R63_POST.replace("mean_n=3", "mean_n=2"))
            )
        )
        with mock.patch.object(fixed_eval, "R63_POST", "variant=h100m3 hop_ms=100"):
            with self.assertRaises(SystemExit):
                fixed_eval.r63_post()

    def test_pending_form(self):
        # 期間は 12/7 に埋めた。未定の形は定数を None に差し替えて見る
        a, b, c = self.period(None, None)
        with a, b, c:
            self.assertTrue(fixed_eval.r63_eval_window_pending())
            self.assertIsNone(fixed_eval.r63_eval_from_dt())
            self.assertIn(
                "R63-EVAL-WINDOW: （0055 で追記）", fixed_eval.r63_expected_lines()
            )
            self.assertIn("R63_EVAL_FROM_TIME", fixed_eval.r63_eval_pending())
            with self.assertRaises(ValueError):
                fixed_eval.r63_in_eval_window("20261207-190000_self_meal")
        # 日だけ・時刻だけ埋めても仮の文のまま
        for frm, t in (("20261207", None), (None, "18:40")):
            with self.subTest(frm=frm, t=t):
                a, b, c = self.period(frm, t)
                with a, b, c:
                    self.assertTrue(fixed_eval.r63_eval_window_pending())
                    self.assertIn(
                        "R63-EVAL-WINDOW: （0055 で追記）", fixed_eval.r63_expected_lines()
                    )
        # 元の日単位の行（12/8 から）は今の定数に合わない
        self.assertFalse(
            fixed_eval.r63_lines_match(synth_0053(window="from=2026-12-08 to=2026-12-10"))
        )

    def test_filled_form(self):
        a, b, c = self.period()
        with a, b, c:
            self.assertFalse(fixed_eval.r63_eval_window_pending())
            self.assertIn(
                "R63-EVAL-WINDOW: from=2026-12-07T18:40+09:00 to=2026-12-10",
                fixed_eval.r63_expected_lines(),
            )
            self.assertNotIn("R63_EVAL_FROM", fixed_eval.r63_eval_pending())
            self.assertNotIn("R63_EVAL_FROM_TIME", fixed_eval.r63_eval_pending())
            self.assertEqual(
                fixed_eval.r63_eval_from_dt().isoformat(), "2026-12-07T18:40:00+09:00"
            )
            text = synth_0053(window="from=2026-12-07T18:40+09:00 to=2026-12-10")
            self.assertTrue(fixed_eval.r63_lines_match(text))
            for bad in (
                "from=2026-12-07T18:41+09:00 to=2026-12-10",
                "from=2026-12-07T18:40+00:00 to=2026-12-10",
                "from=2026-12-07 to=2026-12-10",
            ):
                with self.subTest(bad):
                    self.assertFalse(fixed_eval.r63_lines_match(synth_0053(window=bad)))

    def test_in_window_by_time(self):
        a, b, c = self.period()
        with a, b, c:
            f = fixed_eval.r63_in_eval_window
            self.assertFalse(f("20261207-183959_self_meal"))  # from の 1 秒前
            self.assertFalse(f("20261207-102933_self_water"))  # 同じ日の朝
            self.assertTrue(f("20261207-184000_self_meal"))  # from ちょうど
            self.assertTrue(f("20261207-184001_self_meal"))
            self.assertTrue(f("20261210-235959_self_meal"))  # to の日の終わり
            self.assertFalse(f("20261211-000000_self_meal"))  # to の翌日
            self.assertFalse(f("20261206-235959_self_meal"))  # 前の日
            self.assertFalse(f("20261208-120000"[:14]))  # 形が違う
            self.assertFalse(f("studio-20261208-120000"))
            self.assertFalse(f("20261208-1200001_self_meal"))
            self.assertFalse(f("20261299-120000_self_meal"))  # 日付として読めない
            self.assertEqual(
                fixed_eval.r63_session_start("20261207-184000_self_meal").isoformat(),
                "2026-12-07T18:40:00+09:00",
            )
            # 日単位の検査は意味を変えない（from の日以降の名前は学習側に入らない）
            # （from の時刻より前でも、その日の名前は (iv) で止まる）
            with (
                mock.patch.object(fixed_eval, "R63_TRAIN_CUTOFF", "20261231"),
                self.assertRaises(SystemExit) as cm,
            ):
                fixed_eval.assert_r63_train(
                    tuple(fixed_eval.M4_EXPECTED_TRAIN) + ("20261207-100000_self_meal",),
                    fixed_eval.R63_TRAIN_EXTRA,
                )
            self.assertIn("評価側の窓（2026-12-07 から）", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
