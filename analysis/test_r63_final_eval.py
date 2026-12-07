"""r63_final_eval.py と fixed_eval.assert_r63_eval を合成データで確かめる（#63、
docs/decisions/0053 の 6、plan #63 のステップ 7）。

実行: python -B -m unittest discover -s analysis -v
test_m4_final_eval.py の作り方に合わせ、合成のリポジトリ（0037・0041・0053 の文、
重みの代わりのファイル、DEPLOY_FILES）と root（評価側 1 本の合成のセッション）を
一時フォルダに作る。fixed_eval.REPO_ROOT・R63_MODEL・評価側の R63_* の定数・
train_eval._git を差し替える（このリポジトリの git・docs/log/・data/ は使わない）。
評価側の定数は実物ではまだ None（0053 の仮の文）なので、埋めた後の値を差し込んで
確かめる。候補の装置のセッション（candidate = r63）が data/raw に入ったときに、
split.py・m4_compare.list_train・r63_train.py・m4_final_eval.py・
evaluate_detector.scan_root が誤って読まないことも確かめる。
"""

from __future__ import annotations
import builtins, contextlib, hashlib, io, json, os, tempfile, unittest
from pathlib import Path
from unittest import mock

import evaluate, features_np, fixed_eval, m4_compare as mc, m4_infer
import evaluate_detector as ed
import m4_final_eval as mfe
import r63_final_eval as rfe
import r63_train as rt
import split, studio, train_eval
import test_m4_final_eval as tm4
from test_m4_compare import build_raw, make_dir, production_ok
from test_r63_train import write_rec

HERE = Path(__file__).resolve().parent
REAL_REPO = HERE.parent
HEAD = tm4.HEAD
NOW = tm4.NOW
NAME = "20261208-190000_self_meal"
WATER = "20261206-210000_self_water"  # plan のステップ 6 の water（候補の装置のセッション）
EVAL_FROM, EVAL_TO = "20261208", "20261210"
EVAL_FROM_TIME = "18:40"  # 期間の始まりの時刻（docs/decisions/0055 の 6。合成の値）
# 0053 の R63-EVAL-PROC の値（コードから作らずに書く。0041 の M4-EVAL-PROC と同じ中身）
PROC_VALUE = (
    "range=o-start windows=start>=o-start device-agree=poststepper,ledstepper"
    " breakdown=classify_run,cough_linked,fn_near3s,run_length feat=unused prob-breakdown=none"
)
ONE_NOTE = (
    "評価側は 1 本で、docs/evaluation.md の 3 セッション以上を満たしていない。数字の幅が広い"
)
FORBIDDEN = tm4.FORBIDDEN + ("約", "VE の代替", "risk")
NUMBER_WORDS = tm4.NUMBER_WORDS
EXTRA = fixed_eval.R63_TRAIN_EXTRA


def filled(**over):
    """評価側の定数を埋めた後の値（0053 の 3 行を埋めたときの形）。"""
    v = dict(
        R63_EVAL_FROM=EVAL_FROM,
        R63_EVAL_FROM_TIME=EVAL_FROM_TIME,
        R63_EVAL_TO=EVAL_TO,
        R63_EXPECTED_EVAL=(NAME,),
        R63_EVAL_PROC=PROC_VALUE,
    )
    v.update(over)
    return [(fixed_eval, k, val) for k, val in v.items()]


@contextlib.contextmanager
def patched(pairs):
    with contextlib.ExitStack() as st:
        for obj, name, val in pairs:
            st.enter_context(mock.patch.object(obj, name, val))
        yield


def r63_events(conv=True, rich=True, c=True) -> list:
    ev = [(tm4.O_START, "o", "start")]
    if conv:
        ev.append((tm4.O_START + 100, "o", "conv"))
    if c:
        ev.append((3250, "c", ""))
    s = tm4.BASE_S + (tm4.RICH_S if rich else [])
    ev += [(t, "s", "") for t in s]
    if rich:
        ev.append((85000, "n", ""))
    return sorted(ev, key=lambda e: e[0])


def r63_meta(model_sha: str, code: str, cond="meal") -> dict:
    return {
        "subject": "self",
        "cond": cond,
        "position": "lateral-below-cricoid",
        "band": "sh12jk-strap",
        "firmware_sha": "abc1234",
        "notes": "",
        "fw": "unoq-detector",
        "window_ms": 1000,
        "hop_ms": 250,
        "m4_config": fixed_eval.R63_CONFIG,
        "model": {"path": "m4-t4mm-4.npz", "sha256": model_sha},
        "candidate": "r63",
        "feature_set": features_np.FEAT82_SET,
        "feature_names": list(features_np.FEAT82_NAMES),
        "rpc": False,
        "unoq_detector": {"header": {"code_sha256": code}, "end": None},
        "marker_offset_shift_max_ms": 3,
    }


def write_r63_session(
    root: Path,
    name: str,
    model_sha: str,
    code: str,
    events=None,
    probs=None,
    meta_over=None,
    detect_edit=None,
    cond="meal",
) -> Path:
    d = root / name
    d.mkdir(exist_ok=True)
    meta = r63_meta(model_sha, code, cond)
    meta.update(meta_over or {})
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tm4.write_csv(
        d / "events.csv",
        ["t_ms", "label", "note"],
        [[str(t), lb, nt] for t, lb, nt in (events or r63_events())],
    )
    rows = tm4.device_rows(
        probs if probs is not None else tm4.probs_for(tm4.BASE_RUNS + tm4.RICH_RUNS)
    )
    if detect_edit:
        detect_edit(rows)
    tm4.write_csv(d / "detect.csv", ["t_ms", "window_t_ms", "positive", "prob", "led"], rows)
    tm4.write_csv(
        d / "feat.csv",
        ["t_ms", "window_t_ms"] + [f"f{i}" for i in range(82)],
        [[r[0], r[1]] + [tm4.FEAT_MARK] * 82 for r in rows],
    )
    return d


class Case(unittest.TestCase):
    """1 テストごとに新しい合成のリポジトリと root を作る。"""

    watch_opens = tm4.Case.watch_opens

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.make_repo()
        self.root = self.tmp / "raw"
        self.root.mkdir()
        self.write_session()
        self.marker = self.repo / fixed_eval.R63_MARKER

    def make_repo(self) -> Path:
        repo = self.tmp / "repo"
        (repo / "docs" / "decisions").mkdir(parents=True)
        (repo / "docs" / "log").mkdir(parents=True)
        (repo / "analysis" / "models").mkdir(parents=True)
        (repo / "device" / "unoq").mkdir(parents=True)
        w = repo / "analysis" / "models" / "m4-t4mm-4.npz"
        w.write_bytes(b"synthetic t4mm weights (not a model)")
        self.model_sha = hashlib.sha256(w.read_bytes()).hexdigest()
        self.model_value = f"path=analysis/models/m4-t4mm-4.npz sha256={self.model_sha}"
        (repo / "device" / "unoq" / "a.py").write_text("A = 1\n")
        (repo / mfe.DEPLOY_LIST).write_text("a.py\n")
        self.code = m4_infer.code_sha256([repo / "device" / "unoq" / "a.py"])
        self.const = filled() + [(fixed_eval, "R63_MODEL", self.model_value)]
        self.write_decisions(repo)
        return repo

    def d53_text(self, pairs=None) -> str:
        with patched(pairs if pairs is not None else self.const):
            return "# 0053（合成）\n\n```\n" + "\n".join(fixed_eval.r63_expected_lines()) + "\n```\n"

    def write_decisions(self, repo, d37=None, d41=None, d53=None) -> None:
        if d37 is None:
            d37 = "```\n" + "\n".join(fixed_eval.m4_expected_lines()) + "\n```\n"
        if d41 is None:
            d41 = f"```\n{tm4.PROC_LINE}\n```\n"
        if d53 is None:
            d53 = self.d53_text()
        for rel, text in (
            (fixed_eval.M4_DECISION, d37),
            (mfe.PROC_DECISION, d41),
            (fixed_eval.R63_DECISION, d53),
        ):
            (repo / rel).write_text(text, encoding="utf-8")

    def write_session(self, **kw) -> Path:
        return write_r63_session(self.root, NAME, self.model_sha, self.code, **kw)

    def env(self, git=None, extra=(), const=None):
        return patched(
            [
                (fixed_eval, "REPO_ROOT", self.repo),
                (train_eval, "_git", git or tm4.fake_git()),
                (rfe, "_now", lambda: NOW),
                *(self.const if const is None else const),
                *extra,
            ]
        )

    def run_entry(self, names=(NAME,), git=None, extra=(), const=None, sink=None, out=None):
        out = io.StringIO() if out is None else out
        err = io.StringIO()
        with self.env(git, extra, const):
            code = rfe.run(
                self.root, list(names), f"python analysis/r63_final_eval.py data/raw {NAME}",
                out, err, sink,
            )
        return code, out.getvalue(), err.getvalue()

    def assert_clean(self, out: str, err: str) -> None:
        for w in (*tm4.PROB_MARKS, tm4.FEAT_MARK, *FORBIDDEN):
            self.assertNotIn(w, out + err)

    def assert_no_numbers(self, out: str) -> None:
        for w in NUMBER_WORDS:
            self.assertNotIn(w, out)


class R1PreflightTest(Case):
    """印の前に止まる。root の中を 1 つも開かず、印を作らない。"""

    def check_stop(self, want: str, **kw):
        with self.watch_opens() as log:
            code, out, err = self.run_entry(**kw)
        self.assertEqual(code, 1)
        self.assertEqual(log, [])
        self.assertFalse(self.marker.exists() or self.marker.is_symlink())
        self.assertEqual(out, "")
        self.assertIn("未完了:", err)
        self.assertIn("印の前", err)
        self.assertIn(want, err)
        return err

    def test_pending_does_not_open(self):
        # 評価側の 3 行が仮の文、定数が None の状態（ステップ 7 の前の実物）
        pend = [(fixed_eval, "R63_MODEL", self.model_value)] + [
            (fixed_eval, k, None)
            for k in ("R63_EVAL_FROM", "R63_EVAL_FROM_TIME", "R63_EVAL_TO", "R63_EXPECTED_EVAL", "R63_EVAL_PROC")
        ]
        self.write_decisions(self.repo, d53=self.d53_text(pend))
        err = self.check_stop("未定", const=pend)
        for k in ("R63_EVAL_FROM", "R63_EVAL_FROM_TIME", "R63_EVAL_TO", "R63_EXPECTED_EVAL", "R63_EVAL_PROC"):
            self.assertIn(k, err)
        # 1 つだけ未定でも止まる
        for k in ("R63_EVAL_FROM", "R63_EVAL_FROM_TIME", "R63_EVAL_TO", "R63_EXPECTED_EVAL", "R63_EVAL_PROC"):
            with self.subTest(k):
                c = self.const + [(fixed_eval, k, None)]
                self.write_decisions(self.repo, d53=self.d53_text(c))
                self.check_stop(k, const=c)

    def test_proc_value_must_be_0041(self):
        c = self.const + [(fixed_eval, "R63_EVAL_PROC", "range=o-start")]
        self.write_decisions(self.repo, d53=self.d53_text(c))
        self.check_stop("M4-EVAL-PROC の値と一致しません", const=c)

    def test_git(self):
        self.check_stop("未コミットの変更", git=tm4.fake_git(tracked=" M analysis/x.py\n"))
        self.check_stop("未追跡", git=tm4.fake_git(paths="?? analysis/new.py\n"))

    def test_decisions(self):
        cases = [
            (dict(d37="```\nM4-EVAL: x\n```\n"), "M4- の行"),
            (dict(d41="```\n" + tm4.PROC_LINE.replace("fn_near3s", "fn_near2s") + "\n```\n"), "PROC_LINE"),
            (dict(d53=self.d53_text().replace("to=2026-12-10", "to=2026-12-11")), "R63- の行"),
            (dict(d53=self.d53_text() + "R63-EVAL: x\n"), "R63- の行"),
        ]
        for kw, want in cases:
            with self.subTest(want=want, kw=list(kw)):
                self.write_decisions(self.repo, **kw)
                self.check_stop(want)
                self.write_decisions(self.repo)
        self.check_stop("追跡されていません", git=tm4.fake_git(untracked=[fixed_eval.R63_DECISION]))

    def test_names_must_match_exactly(self):
        for names in ([], [NAME, NAME], ["20261209-190000_self_meal"], [NAME, "20261209-190000_self_meal"]):
            with self.subTest(names=names):
                self.check_stop("R63-EVAL と一致しません", names=names)

    def test_marker_exists(self):
        self.marker.write_text("x")
        for _ in range(2):
            with self.watch_opens() as log:
                code, out, err = self.run_entry()
            self.assertEqual((code, log, out), (1, [], ""))
            self.assertIn("採点し直しません", err)
            if self.marker.is_symlink():
                break
            self.marker.unlink()
            self.marker.symlink_to(self.tmp / "nowhere")
        self.assertTrue(self.marker.is_symlink())  # 消さない・作り直さない

    def test_model_sha(self):
        (self.repo / "analysis" / "models" / "m4-t4mm-4.npz").write_bytes(b"changed")
        self.check_stop("R63-MODEL と違います")

    def test_folder_missing_or_link(self):
        target = self.root / NAME
        moved = self.tmp / "moved"
        target.rename(moved)
        self.check_stop("ありません")
        target.symlink_to(moved, target_is_directory=True)
        self.check_stop("シンボリックリンク")

    def test_overlap_with_training_side(self):
        # 学習側の名前・studio が評価側の実体を指す（リンク）と止まる
        for link, want in (
            (self.root / "studio", "data/raw/studio"),
            (self.root / fixed_eval.M4_EXPECTED_TRAIN[-1], "M4-TRAIN"),
            (self.root / fixed_eval.M4_EXPECTED_EVAL[0], "M4-EVAL"),
        ):
            with self.subTest(want):
                link.symlink_to(self.root / NAME, target_is_directory=True)
                self.check_stop(want)
                link.unlink()
        (self.root / "studio").mkdir()
        (self.root / "studio" / EXTRA[0]).symlink_to(self.root / NAME, target_is_directory=True)
        self.check_stop("R63-TRAIN-EXTRA")


class R2MarkerTest(Case):
    """印は root の中のどのファイルよりも先に作られる。中身・失敗・2 回目。"""

    def test_marker_first_and_content(self):
        with self.watch_opens() as log:
            code, out, err = self.run_entry()
        self.assertEqual(code, 0, err)
        self.assertEqual(log[0], ("marker",))
        opened = [e[1] for e in log if e[0] == "open"]
        self.assertEqual(opened[0], f"{NAME}/meta.json")
        self.assertTrue(all(o.startswith(NAME + "/") for o in opened))
        lines = self.marker.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], rfe.MARKER_HEAD)
        self.assertEqual(lines[1], f"started: {NOW.isoformat(timespec='seconds')}")
        self.assertEqual(lines[2], f"commit: {HEAD}")
        self.assertEqual(lines[3], "decisions: 0037 0041 0053")
        self.assertEqual(lines[4], f"command: python analysis/r63_final_eval.py data/raw {NAME}")
        self.assertEqual(lines[5], f"sessions: {NAME}")
        for w in NUMBER_WORDS + ("満たす", "回/分"):
            self.assertNotIn(w, "\n".join(lines))

    def test_marker_failure_opens_nothing(self):
        real = os.open
        marker = self.marker.resolve()

        def deny(path, flags, *a, **kw):
            if Path(path).resolve() == marker:
                raise PermissionError("denied")
            return real(path, flags, *a, **kw)

        with self.watch_opens() as log, mock.patch("os.open", deny):
            code, out, err = self.run_entry()
        self.assertEqual(code, 1)
        self.assertEqual([e for e in log if e[0] == "open"], [])
        self.assertFalse(self.marker.exists())
        self.assertIn("作れません", err)
        self.assertIn(fixed_eval.R63_MARKER, err)

    def test_o_excl(self):
        # 検査の後・作成の前に別の実行が印を作った（O_EXCL で止まる。評価側は開かない）
        real_check = rfe.check_marker

        def race():
            real_check()
            self.marker.write_text("other run\n")

        with self.watch_opens() as log:
            code, out, err = self.run_entry(extra=[(rfe, "check_marker", race)])
        self.assertEqual(code, 1)
        self.assertEqual([e for e in log if e[0] == "open"], [])
        self.assertIn("既にあります", err)
        self.assertEqual(self.marker.read_text(), "other run\n")

    def test_second_run_stops(self):
        self.assertEqual(self.run_entry()[0], 0)
        with self.watch_opens() as log:
            code, out, err = self.run_entry()
        self.assertEqual((code, log, out), (1, [], ""))
        self.assertIn("採点し直しません", err)


class R3AfterMarkerTest(Case):
    """印の後・数字の前の照合に当たれば、数字を出さずに止まる。印は残る。"""

    def check(self, want: str, **kw):
        self.write_session(**kw)
        code, out, err = self.run_entry()
        self.assertEqual(code, 1, err)
        self.assert_no_numbers(out)
        self.assertNotIn(rfe.COMPLETE_LINE, out)
        self.assertIn("未完了:", err)
        self.assertIn(want, err)
        self.assertTrue(self.marker.is_file())
        self.assertIn(HEAD, out)
        self.assert_clean(out, err)

    def test_meta(self):
        cases = [
            (dict(candidate=None), "キー candidate"),
            (dict(candidate="m4"), "キー candidate"),
            (dict(m4_config=fixed_eval.M4_CONFIG), "キー m4_config"),
            (dict(model={"path": "m4-0038.npz", "sha256": fixed_eval.M4_MODEL.split("sha256=")[1]}), "キー model.sha256"),
            (dict(fw="detector"), "キー fw"),
            (dict(cond="water"), "キー cond"),
            (dict(rpc=True), "キー rpc"),
            (dict(feature_set=None), "キー feature_set"),
            (dict(unoq_detector={"header": {"code_sha256": "f" * 64}, "end": None}), "code_sha256"),
        ]
        for over, want in cases:
            with self.subTest(want=want, over=list(over)):
                self.setUp()
                self.check(want, meta_over=over)

    def test_events_and_rows(self):
        base = r63_events()
        self.check("ちょうど 1 つではない（0 個）", events=[e for e in base if e[2] != "start"])
        self.setUp()
        self.check("o start より前に s", events=sorted(base + [(2500, "s", "")]))
        self.setUp()

        def drop(rows):
            del rows[50]

        self.check("隣との差が 250 ms ではない", detect_edit=drop)

    def test_breakdown_mismatch_stops(self):
        code, out, err = self.run_entry(extra=[(mc, "fp_runs", lambda s, p: [])])
        self.assertEqual(code, 1)
        self.assertIn("誤検出の内訳の合計", err)
        self.assert_no_numbers(out)
        self.assertTrue(self.marker.is_file())

    def test_error_message_hidden(self):
        boom = (evaluate, "event_metrics", mock.Mock(side_effect=ValueError("SECRET 0.4242")))
        code, out, err = self.run_entry(extra=[boom])
        self.assertEqual(code, 1)
        self.assertIn("ValueError", err)
        for h in ("SECRET", "0.4242", "Traceback"):
            self.assertNotIn(h, out + err)


class R4NumbersTest(Case):
    """セッションの数字（aggregate を通さない）、混同行列、切り分け、一致。"""

    def test_hand_counted_without_aggregate(self):
        sink: list = []
        boom = (evaluate, "aggregate", mock.Mock(side_effect=AssertionError("aggregate")))
        code, out, err = self.run_entry(extra=[boom], sink=sink)
        self.assertEqual(code, 0, err)
        self.assertEqual(evaluate.MIN_SESSIONS, 3)  # M4 の規則は変えない
        r = sink[0]
        m = r.metrics
        self.assertEqual((m["swallows"], m["detected"], m["false_positive_runs"]), (7, 5, 6))
        self.assertEqual(r.confusion, {"tp": 5, "fn": 2, "fp": 6, "tn": None})
        p = r.parts
        self.assertEqual(
            p["main"],
            {"after": 1, "before": 1, "motion": 2, "meal_conv": 2, "meal_quiet": 0, "other": 0},
        )
        self.assertEqual((p["missed"], p["missed_near"]), (2, 1))
        self.assertEqual(r.session.n_before, 8)
        self.assertEqual(r.all_windows, tm4.N_WIN - 8)
        self.assertEqual(
            {k: r.agree[k] for k in ("dev1_pc0", "dev0_pc1", "led_stepper", "led_states")},
            {"dev1_pc0": 0, "dev0_pc1": 0, "led_stepper": 0, "led_states": 0},
        )
        self.assertEqual(r.pre.cfg["arch"], "t4mm")  # m4_infer が t4mm の構成を読む
        self.assertEqual((r.pre.cfg["enter"], r.pre.cfg["exit"]), (0.85, 0.65))
        self.assertIn("| 嚥下 | TP 5 | FN 2 |", out)
        self.assertIn("| 非嚥下区間 | FP 6（回） | — |", out)
        self.assertIn(f"- 評価に使ったセッション: {NAME}", out)

    def test_same_as_aggregate_definition(self):
        # evaluate.aggregate の confusion と同じ定義（同じ数字を 3 本に複製して比べる）
        sink: list = []
        code, _, err = self.run_entry(sink=sink)
        self.assertEqual(code, 0, err)
        m = sink[0].metrics
        agg = evaluate.aggregate({"a": m, "b": m, "c": m})
        self.assertEqual(
            {k: v * 3 if v is not None else None for k, v in sink[0].confusion.items()},
            agg["confusion"],
        )


class R5ReportTest(Case):
    """報告の文言: 満たす / 満たさない と 1 本の注記、LED は目安、出さない値。"""

    def test_report_fails_and_note(self):
        code, out, err = self.run_entry()
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertEqual(out.rstrip().splitlines()[-1], rfe.COMPLETE_LINE)
        self.assertIn("- 検出率 0.714（合格線 0.85 以上）: 満たさない", out)
        self.assertRegex(out, r"- 誤検出率 [0-9.]+ 回/分（合格線 1\.0 回/分以下）: 満たさない")
        # 1 本の注記は合格線との比較と同じ箇所（直後の行）
        lines = out.splitlines()
        i = next(k for k, s in enumerate(lines) if s.startswith("- 誤検出率") and "合格線" in s)
        self.assertIn(ONE_NOTE, lines[i + 1])
        self.assertIn("混同行列", out)
        self.assertIn(f"| {NAME} |", out)
        self.assert_clean(out, err)
        led = [s for s in lines if "LED" in s]
        self.assertTrue(led)
        for s in led:
            self.assertIn("目安", s)
            self.assertNotIn("判定", s)
        heads = [
            "## 評価に使ったセッション（1）",
            "## セッションの数字",
            "## 合格線との比較",
            "## 参考値",
            "## 装置と PC の一致",
            "## 届かなかった場合の切り分け",
            "## M4 と並べる",
            "## 注記",
        ]
        pos = [out.index(h) for h in heads]
        self.assertEqual(pos, sorted(pos))
        self.assertNotIn("合算", out.replace("回数の合算", ""))

    def test_report_meets(self):
        n = 2000  # 500 秒。誤検出なし
        runs = [(19500, 20500), (49500, 50500), (79500, 80500)]
        self.write_session(
            events=r63_events(conv=False, rich=False, c=False),
            probs=tm4.probs_for(runs, n=n),
        )
        code, out, err = self.run_entry()
        self.assertEqual(code, 0, err)
        self.assertIn("- 検出率 1.000（合格線 0.85 以上）: 満たす", out)
        self.assertIn("- 誤検出率 0.00 回/分（合格線 1.0 回/分以下）: 満たす", out)
        lines = out.splitlines()
        i = next(k for k, s in enumerate(lines) if s.startswith("- 誤検出率") and "合格線" in s)
        self.assertIn(ONE_NOTE, lines[i + 1])
        self.assertIn("会話なし", out)

    def test_no_feat_conversion(self):
        seen: list = []

        def rec(fn):
            def f(x, *a):
                seen.append(x)
                return fn(x, *a)

            return f

        extra = [
            (mfe, "float", rec(builtins.float)),
            (mfe, "int", rec(builtins.int)),
        ]
        with contextlib.ExitStack() as st:
            for obj, name, val in extra:
                st.enter_context(mock.patch.object(obj, name, val, create=True))
            code, out, err = self.run_entry()
        self.assertEqual(code, 0, err)
        self.assertTrue(seen)
        self.assertNotIn(tm4.FEAT_MARK, seen)

    def test_write_failure(self):
        out = tm4._FailingOut(limit=1500)
        code, text, err = self.run_entry(out=out)
        self.assertEqual(code, 1)
        self.assertIn("未完了:", err)
        self.assertIn("OSError", err)
        self.assertNotIn("SECRETWRITE", text + err)
        self.assertTrue(self.marker.is_file())
        self.assertNotIn(rfe.COMPLETE_LINE, text)

    def test_m4_reference_matches_0041(self):
        d41 = (REAL_REPO / mfe.PROC_DECISION).read_text(encoding="utf-8")
        ref = rfe.M4_REF
        self.assertIn(f"検出率 {ref['det']}（{ref['tp']}/{ref['n']}）", d41)
        self.assertIn(
            f"誤検出率 {ref['fp_rate']} 回/分（{ref['fp']} 回 / 非嚥下 {ref['min']} 分）", d41
        )


class R6ArgsTest(Case):
    def test_args(self):
        for argv in ([], [str(self.root)], [str(self.root), NAME, "--reproduce"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.env(), self.assertRaises(SystemExit) as cm:
                    rfe.main(argv)
                self.assertEqual(cm.exception.code, 2)
                self.assertFalse(self.marker.exists())

    def test_main_and_files(self):
        before_root, before_repo = tm4.files_under(self.root), tm4.files_under(self.repo)
        out = io.StringIO()
        with self.env(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                rfe.main([str(self.root), NAME])
        self.assertEqual(cm.exception.code, 0)
        self.assertTrue(out.getvalue().rstrip().endswith(rfe.COMPLETE_LINE))
        self.assertEqual(tm4.files_under(self.root), before_root)
        self.assertEqual(
            sorted(set(tm4.files_under(self.repo)) - set(before_repo)), [fixed_eval.R63_MARKER]
        )


class R7ConstantsTest(unittest.TestCase):
    """fixed_eval の評価側の定数が、0053 の 3 行を埋めたときにそのまま働くこと。"""

    def test_proc_value(self):
        self.assertEqual(rfe.PROC_VALUE, PROC_VALUE)
        self.assertEqual(tm4.PROC_LINE, "M4-EVAL-PROC: " + PROC_VALUE)

    def test_real_constants_are_pending(self):
        # 採点の手順は埋めた（ステップ 7）。期間は 0055 の 6 で仮の文に戻した（日と時刻は
        # 着けた water の後にメインが埋める）。評価側の名前は採否の後（ステップ 8）
        # 12/7 の採否で評価側も決まり、未定の定数は無い。未定の形は差し替えて見る
        self.assertEqual(fixed_eval.r63_eval_pending(), [])
        with mock.patch.object(fixed_eval, "R63_EXPECTED_EVAL", None):
            self.assertEqual(fixed_eval.r63_eval_pending(), ["R63_EXPECTED_EVAL"])
            with self.assertRaises(SystemExit) as cm:
                fixed_eval.assert_r63_eval([NAME])
            self.assertIn("未定", str(cm.exception))

    def test_filled_lines(self):
        with patched(filled()):
            lines = fixed_eval.r63_expected_lines()
            self.assertEqual(fixed_eval.r63_eval_pending(), [])
            fixed_eval.assert_r63_eval([NAME])
        self.assertEqual(
            lines[-3:],
            [
                "R63-EVAL-WINDOW: from=2026-12-08T18:40+09:00 to=2026-12-10",
                f"R63-EVAL: {NAME}",
                f"R63-EVAL-PROC: {PROC_VALUE}",
            ],
        )

    def test_assert_r63_eval_stops(self):
        cases = [
            (filled(), [NAME, NAME], "一致しません"),
            (filled(), ["20261209-190000_self_meal"], "一致しません"),
            (filled(R63_EXPECTED_EVAL=(NAME, "20261209-190000_self_meal")),
             [NAME, "20261209-190000_self_meal"], "1 本です"),
            (filled(R63_EXPECTED_EVAL=("20261208-190000_self_water",)),
             ["20261208-190000_self_water"], "self の meal"),
            (filled(R63_EXPECTED_EVAL=("20261211-190000_self_meal",)),
             ["20261211-190000_self_meal"], "窓"),
            (filled(R63_EVAL_FROM="20261130"), [NAME], "締め"),
            (filled(R63_EVAL_FROM="20261211"), [NAME], "締め"),
            (filled(R63_EXPECTED_EVAL=(fixed_eval.M4_EXPECTED_EVAL[0],), R63_EVAL_FROM="20261030",
                    R63_EVAL_TO="20261101") + [(fixed_eval, "R63_TRAIN_CUTOFF", "20261001")],
             [fixed_eval.M4_EXPECTED_EVAL[0]], "M4 の学習側・評価側"),
        ]
        for pairs, names, want in cases:
            with self.subTest(want=want, names=names), patched(pairs):
                with self.assertRaises(SystemExit) as cm:
                    fixed_eval.assert_r63_eval(names)
                self.assertIn(want, str(cm.exception))


class R8TrainGuardFilledTest(unittest.TestCase):
    """窓を埋めた後、学習の入口（r63_train.py）は評価側の名前を開かず、入れない。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = build_raw(Path(tmp.name))
        # 評価側（窓の中）の候補のセッション。開くと止まる中身にする
        tm4_d = self.root / NAME
        tm4_d.mkdir()
        (tm4_d / "meta.json").write_text("{not json", encoding="utf-8")
        (tm4_d / "detect.csv").write_text("x\n", encoding="utf-8")
        for n in EXTRA:
            write_rec(self.root / "studio" / n)
        with patched([(fixed_eval, "M4_EXPECTED_TRAIN", None), (fixed_eval, "M4_EXPECTED_EVAL", None)]):
            self.names = mc.list_train(self.root).train

    def test_main_does_not_open_eval(self):
        class Reached(Exception):
            pass

        opened: list = []
        real_meta = split._meta

        def spy(p):
            opened.append(Path(p).name)
            return real_meta(p)

        eval_dir = (self.root / NAME).resolve()
        real_open = builtins.open

        def b_open(file, *a, **kw):
            try:
                if eval_dir in Path(file).resolve().parents:
                    opened.append("open:" + str(file))
            except TypeError:
                pass
            return real_open(file, *a, **kw)

        argv = [str(self.root), "--cv", "--arch", "t4mm", "--studio-pos=-0.25:0.75"]
        argv += [a for n in EXTRA for a in ("--extra", n)]
        with (
            production_ok(self.names),
            patched(filled()),
            mock.patch.object(rt, "check_inputs", return_value=["- commit: x"]),
            mock.patch.object(rt, "_load_recordings", side_effect=Reached),
            mock.patch.object(split, "_meta", side_effect=spy),
            mock.patch("builtins.open", b_open),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(Reached):
                rt.main(argv)
        self.assertNotIn(NAME, opened)
        self.assertFalse(any(o.startswith("open:") for o in opened))

    def test_assert_r63_train_with_filled_window(self):
        with patched(filled() + [(fixed_eval, "R63_TRAIN_CUTOFF", "20261231")]):
            # R63-EVAL の名前（締めを広げても止まる）
            with self.assertRaises(SystemExit) as cm:
                fixed_eval.assert_r63_train(tuple(self.names) + (NAME,), EXTRA)
            self.assertIn("R63-EVAL", str(cm.exception))
            # 窓の中のほかの名前
            with self.assertRaises(SystemExit) as cm:
                fixed_eval.assert_r63_train(tuple(self.names) + ("20261209-120000_self_meal",), EXTRA)
            self.assertIn("評価側の窓", str(cm.exception))
            fixed_eval.assert_r63_train(self.names, EXTRA)


class R9CandidateSessionsTest(unittest.TestCase):
    """候補の装置のセッション（candidate = r63、fw = unoq-detector）が data/raw に
    入ったときの、ほかの入口の扱い（plan のステップ 6 の water と評価の meal）。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = build_raw(self.tmp, late=False)  # split.py が読める中身だけ
        for n, cond in ((WATER, "water"), (NAME, "meal")):
            write_r63_session(self.root, n, "0" * 64, "1" * 64, cond=cond)

    def test_split(self):
        for k in range(4):  # M1 の分割に要る本数（評価 3 + 学習 1）
            make_dir(self.root, f"2026092{k}-100000_self_water", meta={"fw": None},
                     files=("imu.csv", "audio.wav"))
        out = split.split_sessions(self.root, kind="m1")
        self.assertIn(WATER, out["detector"])
        self.assertIn(NAME, out["detector"])
        self.assertNotIn(NAME, out["train"] + out["eval"])
        th = split.split_sessions(self.root, kind="throat")
        self.assertIn(NAME, th["excluded"])
        self.assertNotIn(NAME, th["train"] + th["eval"])

    def test_list_train_does_not_open(self):
        opened: list = []
        real = split._meta

        def spy(p):
            opened.append(p.name)
            return real(p)

        with (
            patched([(fixed_eval, "M4_EXPECTED_TRAIN", None), (fixed_eval, "M4_EXPECTED_EVAL", None)]),
            mock.patch.object(split, "_meta", side_effect=spy),
        ):
            L = mc.list_train(self.root)
        self.assertIn(NAME, L.eval_window)
        self.assertIn(WATER, L.eval_window)
        self.assertNotIn(NAME, opened)
        self.assertNotIn(WATER, opened)

    def test_scan_root(self):
        # M2 の入口: fw が detector でない self の meal で止まる（M4 のセッションと同じ。
        # 誤って M2 の対象として読まない）。water は対象外で飛ばす
        only = self.tmp / "only"
        only.mkdir()
        write_r63_session(only, WATER, "0" * 64, "1" * 64, cond="water")
        self.assertEqual(ed.scan_root(only), [])
        write_r63_session(only, NAME, "0" * 64, "1" * 64)
        with self.assertRaises(SystemExit) as cm:
            ed.scan_root(only)
        self.assertIn(NAME, str(cm.exception))


class R9bM4EntryIgnoresR63(tm4.Case):
    """M4 の入口（m4_final_eval.py）は、root に候補のセッションがあっても開かない。
    （実物では M4 の印があるので最初の検査で止まる。ここは印の無い合成のリポジトリ）"""

    def test_m4_entry_does_not_open_r63(self):
        for n, cond in ((WATER, "water"), (NAME, "meal")):
            write_r63_session(self.root, n, "0" * 64, "1" * 64, cond=cond)
        with self.watch_opens() as log:
            code, out, err = self.run_entry()
        self.assertEqual(code, 0, err)
        opened = [e[1] for e in log if e[0] == "open"]
        self.assertTrue(opened)
        self.assertFalse(any(o.startswith((NAME, WATER)) for o in opened))
        self.assertNotIn(NAME, out)


class R9cR63EntryIgnoresOthers(Case):
    """R63 の入口は、root のほかのセッション（M4 の評価側の名前など）を開かない。"""

    def test_only_the_one(self):
        for n in fixed_eval.M4_EXPECTED_EVAL:
            tm4_d = self.root / n
            tm4_d.mkdir()
            (tm4_d / "meta.json").write_text("{not json", encoding="utf-8")
        write_r63_session(self.root, WATER, self.model_sha, self.code, cond="water")
        with self.watch_opens() as log:
            code, out, err = self.run_entry()
        self.assertEqual(code, 0, err)
        opened = [e[1] for e in log if e[0] == "open"]
        self.assertTrue(all(o.startswith(NAME + "/") for o in opened))


if __name__ == "__main__":
    unittest.main()
