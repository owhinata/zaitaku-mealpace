"""studio.py on synthetic recordings in a temporary directory (no data/).
Brought over from xiao-esp32s3 770a5ea (docs/decisions/0053)."""

from __future__ import annotations
import tempfile, unittest, wave
from pathlib import Path

import numpy as np

import features_v2, studio, train_eval


def write_rec(d: Path, seconds=12.0, rows=(), seed=0, name="20260101-000000_x"):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = (300 * rng.standard_normal(int(seconds * 16000))).astype("<i2")
    with wave.open(str(d / f"{name}.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(x.tobytes())
    if rows is not None:
        lines = ["sample,seconds,kind,probability,text"]
        for s, k in rows:
            lines.append(f"{s},{s / 16000:.3f},{k},{'0.9' if k == 'indication' else ''},")
        (d / f"{name}.marks.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return x


class ReviewTest(unittest.TestCase):
    def test_rules(self):
        marks = [
            (1.0, "indication"),  # hit, taken by the swallow mark at 1.5
            (1.5, "swallow"),
            (4.0, "indication"),  # marked false
            (4.0, "false"),
            (6.0, "indication"),  # marked false by the mark at 9.5
            (9.0, "swallow"),  # no hit near it: a missed swallow
            (9.5, "false"),  # the latest indication at or before it: 6.0
            (11.0, "other"),
        ]
        r = studio.review(marks)
        self.assertEqual(r["false"], [4.0, 6.0])
        self.assertEqual(r["hits"], [1.0])
        self.assertEqual(r["swallows"], [1.5, 9.0])

    def test_false_skips_taken(self):
        r = studio.review([(1.0, "indication"), (2.0, "indication"),
                           (3.0, "false"), (3.5, "false"), (4.0, "false")])
        self.assertEqual(r["false"], [1.0, 2.0])
        self.assertEqual(r["swallows"], [])

    def test_hit_without_mark_is_swallow(self):
        r = studio.review([(2.0, "indication")])
        self.assertEqual(r["swallows"], [2.0])


class SetupRowTest(unittest.TestCase):
    def test_setup_rows_are_read_and_give_no_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            plain = d / "plain.marks.csv"
            plain.write_text(
                "sample,seconds,kind,probability,text\n"
                "16000,1.000,indication,0.9000,\n"
                "32000,2.000,false,,\n"
                "64000,4.000,swallow,,\n",
                encoding="utf-8",
            )
            setup = d / "setup.marks.csv"
            setup.write_text(
                "sample,seconds,kind,probability,text\n"
                "0,0.000,setup,,model=m4-0038.npz spike_filter=off mains=50\n"
                "16000,1.000,indication,0.9000,\n"
                "24000,1.500,setup,,model=- spike_filter=off mains=50\n"
                "24000,1.500,setup,,\"model=m4,x.npz spike_filter=on mains=50\"\n"
                "32000,2.000,false,,\n"
                "64000,4.000,swallow,,\n",
                encoding="utf-8",
            )
            marks = studio.read_marks(setup)
            self.assertEqual(
                [k for _, k in marks],
                ["setup", "indication", "setup", "setup", "false", "swallow"],
            )
            self.assertEqual(studio.review(marks), studio.review(studio.read_marks(plain)))
            self.assertEqual(studio.review(marks)["false"], [1.0])
            self.assertEqual(studio.review(marks)["swallows"], [4.0])


class LoadTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "rec"
        self.x = write_rec(
            self.dir,
            rows=[(32000, "indication"), (32000, "false"), (128000, "swallow")],
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_spec(self):
        s = studio.parse_spec(f"{self.dir}@2:7.5")
        self.assertEqual((s.a_s, s.b_s), (2.0, 7.5))
        self.assertEqual(s.name, "studio:rec@2:7.5")
        self.assertEqual(studio.parse_spec(str(self.dir)).name, "studio:rec")
        self.assertEqual(studio.parse_spec(f"{self.dir}@5:").b_s, None)
        for bad in (f"{self.dir}@5", f"{self.dir}@5:2"):
            with self.assertRaises(ValueError):
                studio.parse_spec(bad)

    def test_whole(self):
        r = studio.load(str(self.dir), "mfe40")
        d = r.data
        self.assertEqual(len(d.labels), 1 + (12 * 16000 - 16000) // 4000)
        np.testing.assert_allclose(d.feats.t_start_s, 0.25 * np.arange(len(d.labels)))
        self.assertTrue(d.feats.valid.all())
        self.assertEqual(d.swallows, [8.0])
        self.assertEqual(r.false_indications, [2.0])
        np.testing.assert_array_equal(
            d.labels, train_eval.window_labels(d.feats.t_start_s, [8.0])
        )
        x = self.x / 32768.0
        np.testing.assert_array_equal(
            d.feats.X[3],
            features_v2.mfe_one(x[12000:28000].astype(np.float32)),
        )

    def test_range_and_only_mfe40(self):
        r = studio.load(f"{self.dir}@6:12", "mfe40")
        d = r.data
        self.assertEqual(d.t0_s, 6.0)
        self.assertEqual(d.duration_s, 6.0)
        self.assertEqual(d.feats.t_start_s[0], 6.0)
        self.assertLessEqual(d.feats.t_start_s[-1] + 1.0, 12.0)
        self.assertEqual(d.swallows, [8.0])
        y = (self.x / 32768.0).astype(np.float32)
        np.testing.assert_array_equal(
            d.feats.X[0], features_v2.mfe_one(y[96000:112000])
        )
        # xiao-esp32s3 の前段の組・メル下限の変種は取り込んでいない（0053）
        for s in ("mfe40ms", "mfe40f200", "a52"):
            with self.subTest(s), self.assertRaises(ValueError):
                studio.load(str(self.dir), s)
        a = studio.load(f"{self.dir}@0:6", "mfe40").data
        self.assertEqual(a.swallows, [])
        self.assertLessEqual(a.feats.t_start_s[-1] + 1.0, 6.0)

    def test_no_marks_and_bad_wav(self):
        d2 = Path(self._tmp.name) / "nomarks"
        write_rec(d2, seconds=3.0, rows=None)
        r = studio.load(str(d2), "mfe40")
        self.assertEqual(r.data.swallows, [])
        self.assertTrue((r.data.labels == train_eval.NEGATIVE).all())
        d3 = Path(self._tmp.name) / "stereo"
        d3.mkdir()
        with wave.open(str(d3 / "a.wav"), "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(b"\0" * 64000)
        with self.assertRaises(SystemExit):
            studio.load(str(d3), "mfe40")


class PositiveRangeTest(unittest.TestCase):
    P, N, U = train_eval.POSITIVE, train_eval.NEGATIVE, train_eval.UNUSED

    def expected(self, t, swallows, a, b):
        """The rule written out per window."""
        c = t + 0.5
        out = []
        for ci in c:
            if any(s + a <= ci <= s + b for s in swallows):
                out.append(self.P)
            elif any(s <= ci <= s + 1.0 for s in swallows):
                out.append(self.U)
            elif any(s - 0.5 <= ci <= s + 1.5 for s in swallows):
                out.append(self.U)
            else:
                out.append(self.N)
        return np.array(out, dtype=np.int8)

    def test_parse_pos(self):
        self.assertEqual(studio.parse_pos("0:1"), (0.0, 1.0))
        self.assertEqual(studio.parse_pos("-0.3:0.5"), (-0.3, 0.5))
        for bad in ("0", "1:0", "0.5:0.5", "a:1", "0:", ":1", "nan:1", "0:inf"):
            with self.subTest(bad), self.assertRaises(ValueError):
                studio.parse_pos(bad)
        self.assertEqual(studio.pos_text((-0.3, 0.5)), "[t - 0.3, t + 0.5]")
        self.assertEqual(studio.DEFAULT_POS_S, (0.0, train_eval.LABEL_POS_S))

    def test_default_is_window_labels(self):
        t = 0.25 * np.arange(80)
        for sw in ([], [8.0], [3.0, 3.6, 12.0]):
            want = train_eval.window_labels(t, sw)
            got = studio.window_labels(t, sw)
            np.testing.assert_array_equal(got, want)
            self.assertEqual(got.dtype, want.dtype)
            np.testing.assert_array_equal(studio.window_labels(t, sw, (0.0, 1.0)), want)

    def test_ranges(self):
        t = 0.25 * np.arange(80)
        c = t + 0.5
        for a, b in ((-0.25, 0.25), (-0.5, 0.5), (0.2, 0.6), (0.0, 2.0), (-1.0, -0.25)):
            with self.subTest((a, b)):
                got = studio.window_labels(t, [8.0], (a, b))
                np.testing.assert_array_equal(got, self.expected(t, [8.0], a, b))
                pos = (c >= 8.0 + a) & (c <= 8.0 + b)
                self.assertTrue((got[pos] == self.P).all())
                self.assertFalse((got[~pos] == self.P).any())
                # a window positive by the default rule is never negative
                was = train_eval.window_labels(t, [8.0]) == self.P
                self.assertFalse((got[was] == self.N).any())
        got = studio.window_labels(t, [8.0], (-0.25, 0.25))
        np.testing.assert_array_equal(np.flatnonzero(got == self.P), [29, 30, 31])
        # the rest of [t, t + 1.0] (centres 8.5 .. 9.0) and the margin are unused
        self.assertTrue((got[32:37] == self.U).all())
        self.assertEqual(got[27], self.N)  # centre 7.25: outside the margin
        self.assertEqual(got[28], self.U)  # centre 7.5: margin
        # a range beyond the margin turns negatives positive
        far = studio.window_labels(t, [8.0], (0.0, 2.0))
        self.assertEqual(far[38], self.P)  # centre 10.0
        self.assertEqual(train_eval.window_labels(t, [8.0])[38], self.N)

    def test_neighbouring_swallows(self):
        t = 0.25 * np.arange(80)
        sw = [8.0, 9.0]
        got = studio.window_labels(t, sw, (-0.25, 0.25))
        np.testing.assert_array_equal(got, self.expected(t, sw, -0.25, 0.25))
        c = t + 0.5
        at = lambda x: got[int(np.flatnonzero(np.isclose(c, x))[0])]
        self.assertEqual(at(8.25), self.P)
        self.assertEqual(at(8.5), self.U)  # positive for 8.0 by default, in no range
        self.assertEqual(at(8.75), self.P)  # in the range of 9.0
        self.assertEqual(at(9.0), self.P)
        self.assertEqual(at(9.5), self.U)
        self.assertEqual(at(10.75), self.N)

    def test_load_with_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "rec"
            write_rec(d, rows=[(128000, "swallow")])
            plain = studio.load(str(d), "mfe40").data
            moved = studio.load(str(d), "mfe40", (-0.25, 0.25)).data
            np.testing.assert_array_equal(moved.feats.X, plain.feats.X)
            np.testing.assert_array_equal(
                moved.labels, studio.window_labels(plain.feats.t_start_s, [8.0], (-0.25, 0.25))
            )
            self.assertEqual(int((moved.labels == self.P).sum()), 3)


if __name__ == "__main__":
    unittest.main()
