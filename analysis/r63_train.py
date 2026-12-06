"""R63（#63、docs/decisions/0053）の学習の入口: M4 の学習側（0037 の M4-TRAIN、26 本）に
AudioStudio の録音（0053 の R63-TRAIN-EXTRA、data/raw/studio/<名前>/）を足し、CNN の構造
（m4_arch.py）を選んで交差検証・最終モデルを作る。

xiao-esp32s3 の model/analysis/m4_variant.py（770a5ea。t4mm は 75585b3、候補 m4-t4mm-4 は
43ac6a6 の学習）から、候補の再現に要る経路だけを取り込んだもの（plan #63 の 2 節）。
特徴量の組は mfe40 に固定（--set は無い）。--hum・--front・--shift・--grid* と、メル下限の
変種・mains_spike の前段は取り込んでいない。学習の本体（データの並べ方、compare.cnn_fit の
呼び方、保存）は m4_variant.py のまま変えない（0053 の 9 の sha256 の照合のため）。

M4 の記録（0037・0038・0041 の数字、m4_compare.py・m4_final_eval.py）は変えない。ここで
作るのは M4 の結果ではない。

使い方（リポジトリの根から）:
  python -B analysis/r63_train.py data/raw --arch t4mm \\
      --extra 20261128-135739 --extra 20261128-205045 --extra 20261129-202857 \\
      --extra 20261130-134451 --extra 20261128-163923 --extra 20261128-164543 \\
      --studio-pos=-0.25:0.75 --final-model OUT.npz
      R63 の候補の最終モデル（0053 の R63-CONFIG。既にあるファイルは上書きしない）。
      --extra は R63-TRAIN-EXTRA の名前を、その並びのとおりに全部与える（ほかは止まる）。
  --cv      学習側の収集日ごとの交差検証（--extra は全 fold の学習側。検証側にしない）。
            数字は楽観側の参考で、合否には使わない（0053 の 9）。
  --test NAME[@A:B]  data/raw/studio/NAME の録音を各 fold のモデル（--cv）か保存した
            モデル（--final-model）で数える（参考。0053 の 6.4）。
  --models M.npz [...] --test NAME  学習なしで、与えたモデルで --test を数える。
  --arch NAME    m4_arch.py の構造（base・mm・t4mm・tcmm。既定 base）。
  --extra-weight W  --extra の窓の損失の重み（既定 1）。
  --studio-pos A:B  --extra の録音の陽性の窓（studio.window_labels。0053 の 4 は -0.25:0.75）。
  --allow-dirty  追跡しているファイルに未コミットの変更があっても走らせる（報告に書く）。

検査（データを読む前）: 0037 の M4- の行・0038 の M4-CONFIG・M4-MODEL の行・0053 の R63- の
行が fixed_eval.py の定数と一致すること、未コミットの変更が無いこと（--allow-dirty を除く）、
学習側の一覧（m4_compare.list_train、M4_EXPECTED_TRAIN）、--extra が R63_TRAIN_EXTRA と並びまで
一致すること（fixed_eval.assert_r63_train）、data/raw/studio とその下の各録音がシンボリック
リンクでない実ディレクトリで、中身が通常のファイルだけで、実体（realpath）が互いに重ならない
こと。評価側（M4-EVAL・R63-EVAL）の名前は開かない。

標準出力には集計値（数・率・中央値）だけを出す。波形・特徴量・窓ごとの確率は出さず、書かない。
"""

from __future__ import annotations
import argparse, os, stat, time
from pathlib import Path
from typing import Sequence

import numpy as np

import fixed_eval, m4_compare as mc
import m4_arch, postprocess, studio, train_eval
from m4_arch import BASE, load_model, model_prob
from m4_infer import CNN_SET, config_mask, parse_config

TOUCH_S = 7.0  # a false indication's interval: from its time for 7 s


def variant_config() -> str:
    """fixed_eval.M4_CONFIG（set=mfe40。m4_variant.variant_config("mfe40") と同じ値）。"""
    base = fixed_eval.M4_CONFIG
    if base is None or not base.startswith(f"set={CNN_SET} "):
        raise SystemExit("fixed_eval.M4_CONFIG が set=mfe40 で始まりません")
    parse_config(base)
    return base


def check_inputs(allow_dirty: bool) -> list:
    """The checks before any data is read: the fixed training list and the
    0037 / 0038 lines as m4_compare's production run checks them, the 0053
    R63- lines, and no uncommitted change unless allow_dirty. Returns the
    report's note lines."""
    if fixed_eval.M4_EXPECTED_TRAIN is None:
        raise SystemExit("fixed_eval.M4_EXPECTED_TRAIN が None です")
    text = (fixed_eval.REPO_ROOT / fixed_eval.M4_DECISION).read_text(
        encoding="utf-8"
    )
    if not fixed_eval.m4_lines_match(text):
        raise SystemExit(
            f"{fixed_eval.M4_DECISION} の M4- の行が fixed_eval.py の定数と一致しません"
        )
    if not fixed_eval.m4_config_file_matches():
        raise SystemExit(
            f"{fixed_eval.M4_CONFIG_DECISION} の M4-CONFIG の行が fixed_eval.M4_CONFIG と一致しません"
        )
    if not fixed_eval.r63_file_matches():
        raise SystemExit(
            f"{fixed_eval.R63_DECISION} の R63- の行が fixed_eval.py の定数と一致しません"
            "（またはファイルがありません）"
        )
    notes = [f"- commit: {train_eval.git_commit()}"]
    if train_eval.git_dirty():
        if not allow_dirty:
            raise SystemExit(
                "未コミットの変更があります（または git が使えません）。コミットしてから実行するか、"
                "実験として --allow-dirty を付けてください"
            )
        notes.append(
            "- **--allow-dirty**: tracked files had uncommitted changes; the "
            "numbers are not reproducible from the commit alone"
        )
    return notes


# --- data/raw/studio の録音の検査（名前だけ・lstat だけ。中は開かない） ---


def _real_dir(p: Path, what: str) -> None:
    try:
        st = os.lstat(p)
    except OSError:
        raise SystemExit(f"{what}がありません: {p}") from None
    if stat.S_ISLNK(st.st_mode):
        raise SystemExit(f"{what}がシンボリックリンクです: {p}")
    if not stat.S_ISDIR(st.st_mode):
        raise SystemExit(f"{what}がディレクトリではありません: {p}")


def _check_name(name: str, opt: str) -> None:
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or os.sep in name
        or "@" in name
    ):
        raise SystemExit(f"{opt} は data/raw/studio の直下の名前で与えます: {name!r}")


def studio_dirs(root: Path, names: Sequence[str], opt: str = "--extra") -> list:
    """root/studio/<名前> のパス（names の順）。root/studio と各録音がシンボリック
    リンクでない実ディレクトリで、録音の中が通常のファイル（リンクでない）だけで、
    実体（realpath）が互いに重ならないことを確かめる。ファイルの中身は開かない。"""
    root = Path(root)
    base = root / fixed_eval.R63_STUDIO_DIR
    _real_dir(base, "AudioStudio の録音の置き場（data/raw/studio）")
    real_base = Path(os.path.realpath(base))
    out, reals = [], []
    for n in names:
        _check_name(n, opt)
        p = base / n
        _real_dir(p, f"{opt} の録音のフォルダ")
        for q in sorted(p.iterdir()):
            if not stat.S_ISREG(os.lstat(q).st_mode):
                raise SystemExit(
                    f"{opt} の録音のフォルダに通常のファイルでないものがあります: {q}"
                )
        r = Path(os.path.realpath(p))
        if not r.is_relative_to(real_base) or r == real_base:
            raise SystemExit(f"{opt} の録音の実体が data/raw/studio の下にありません: {n}")
        for other_name, o in reals:
            if r == o or r.is_relative_to(o) or o.is_relative_to(r):
                raise SystemExit(
                    f"{opt} の録音の実体が重なります: {other_name} と {n}"
                )
        reals.append((n, r))
        out.append(p)
    return out


def recording_specs(root: Path, texts: Sequence[str], extra_paths=()) -> list:
    """--test NAME[@A:B] → studio.Spec（パスは root/studio/NAME）。録音の検査は
    studio_dirs と同じ。--extra と同じ実体は数えない（学習に入った録音）。"""
    specs = []
    for t in texts:
        name, sep, rng = str(t).partition("@")
        (p,) = studio_dirs(root, [name], "--test")
        r = Path(os.path.realpath(p))
        for e in extra_paths:
            if Path(os.path.realpath(e)) == r:
                raise SystemExit(f"--test に --extra の録音があります: {name}")
        specs.append(studio.parse_spec(str(p) + (sep + rng if sep else "")))
    return specs


# --- m4_variant.py から（学習の本体は変えない） ---


def _loader():
    def load(root, names, lr=False):
        return mc.load_all(root, names, lr=False)

    return load


def cached_loader(loader):
    """Reads once and returns the same data to later calls with the same
    names (--cv and --final-model in one run)."""
    cache: dict = {}

    def load(root, names, lr=False):
        key = tuple(names)
        if key not in cache:
            cache[key] = loader(root, names)
        return cache[key]

    return load


def _cells(m: dict | None) -> str:
    if m is None:
        return "- | - | -"
    return (
        f"{train_eval._rate(m['detection_rate'])} ({m['detected']}/{m['swallows']}) | "
        f"{train_eval._per_min(m['false_positives_per_min'])} "
        f"({m['false_positive_runs']} / {m['non_swallow_min']:.2f} min)"
    )


def weighted_fit(extra_names, weight: float, fit=None):
    """The CNN fit with the loss weight `weight` on every window of the
    sessions named in extra_names (compare.cnn_fit's sample_weight, the path
    of hard_negative=w3.0; the positive weight still counts windows). With
    weight 1 or no extra session in the data it is the plain fit."""
    if fit is None:
        import compare

        fit = compare.cnn_fit
    extra_names = frozenset(extra_names)
    if weight == 1.0 or not extra_names:
        return fit

    def f(data, where, seed):
        if not any(d.name in extra_names for d in data):
            return fit(data, where, seed)
        sw = [
            np.full(len(d.labels), weight)
            if d.name in extra_names
            else np.ones(len(d.labels))
            for d in data
        ]
        return fit(data, where, seed, sample_weight=sw)

    return f


def recording_metrics(prob, d, false_t, cfg) -> dict:
    """Aggregate numbers of one recording's windows: indications (rising
    edges of the configuration's post-processing output, as the stream shows
    them), the fraction of windows with probability >= enter, and the median
    probability of the windows whose centre is inside / outside the false
    indications' intervals [t, t + TOUCH_S)."""
    f = d.feats
    prob = np.asarray(prob)
    m = config_mask(cfg, prob, f.valid, f.t_start_s)
    rises = int(np.sum(m & ~np.concatenate(([False], m[:-1])))) if len(m) else 0
    c = f.t_start_s + 0.5
    inside = np.zeros(len(c), dtype=bool)
    for t in false_t:
        inside |= (c >= t) & (c < t + TOUCH_S)
    med = lambda a: float(np.median(a)) if len(a) else float("nan")
    return {
        "windows": len(prob),
        "indications": rises,
        "frac_enter": float(np.mean(prob >= cfg["enter"])) if len(prob) else float("nan"),
        "median_in": med(prob[inside]),
        "median_out": med(prob[~inside]),
        "n_in": int(inside.sum()),
    }


REC_HEAD = [
    "| model | recording | windows (in touch) | indications | windows >= 0.85 "
    "| median p, touch | median p, outside |",
    "|---|---|---|---|---|---|---|",
]


def _rec_line(label: str, rec, r: dict) -> str:
    return (
        f"| {label} | {rec.spec.name} | {r['windows']} ({r['n_in']}) | "
        f"{r['indications']} | {r['frac_enter']:.3f} | {r['median_in']:.3f} | "
        f"{r['median_out']:.3f} |"
    )


def _load_recordings(specs, pos=studio.DEFAULT_POS_S):
    return [studio.load(s, CNN_SET, pos) for s in specs]


def _pos_note(x_data, studio_pos) -> str:
    """The extra recordings' positive range and label counts for the report
    ("" for the default range)."""
    if studio_pos is None or tuple(studio_pos) == studio.DEFAULT_POS_S:
        return ""
    n_pos = sum(int((d.labels == train_eval.POSITIVE).sum()) for d in x_data)
    n_unused = sum(int((d.labels == train_eval.UNUSED).sum()) for d in x_data)
    return (
        f"; positive windows: centre in {studio.pos_text(studio_pos)} of each "
        f"swallow (--studio-pos), {n_pos} positive / {n_unused} unused"
    )


def _arch_lines(arch: str) -> list:
    return [] if arch == BASE else [f"- network: {m4_arch.describe(arch)}"]


def _fit_score(arch: str, fit, score) -> tuple:
    """fit and score for the network arch (None keeps m4_compare.Trainer's
    defaults, compare.cnn_fit / cnn_score, for base)."""
    if arch == BASE:
        return fit, score
    return fit or m4_arch.arch_fit(arch), score or m4_arch.arch_score(arch)


def cv(root: Path, fit=None, score=None, loader=None, extras=(), tests=(),
       extra_weight: float = 1.0, arch: str = BASE, studio_pos=None):
    """The C4 x P2 cross-validation of m4_compare.run (mfe40) with the
    network arch (m4_arch; fit / score default to that arch's).
    studio_pos (the extras' positive range) is only reported.
    extras (studio.Recording) join the training side of every fold (never
    the validation side; the folds stay those of the training-side
    sessions); tests (studio.Recording) are scored by each fold's models.
    Returns (report lines, {"fixed": M4Row, "grid": M4Row})."""
    cfg = parse_config(variant_config())
    t_all = time.perf_counter()
    root = Path(root)
    listing = mc.list_train(root)
    names = listing.train
    d_cnn, _, _ = (loader or _loader())(root, names)
    x_data = [r.data for r in extras]
    fit, score = _fit_score(arch, fit, score)
    trainer = mc.Trainer(
        weighted_fit([d.name for d in x_data], extra_weight, fit), score
    )
    plain, folds = {}, []
    test_p: dict = {}  # (fold, test index) -> [prob per seed]
    for seed in cfg["seeds"]:
        scored = []
        for gname, val in mc.outer_groups(d_cnn):
            vn = {d.name for d in val}
            rest = [d for d in d_cnn if d.name not in vn] + x_data
            where = (
                f"CNN の交差検証の fold（検証側 = {gname}: "
                f"{', '.join(sorted(vn))}、種 {seed}）"
            )
            m = trainer.plain(rest, seed, where)
            if gname not in folds:
                folds.append(gname)
            scored.extend(trainer.scored(m, d, "外側") for d in val)
            for i, r in enumerate(tests):
                test_p.setdefault((gname, i), []).append(
                    trainer.scored(m, r.data, "test").prob
                )
        plain[seed] = scored
    scored = mc._ensemble([plain[s] for s in cfg["seeds"]])
    fixed_op = mc.Op(
        "P2",
        enter=cfg["enter"],
        exit=cfg["exit"],
        refractory_s=cfg["refractory_s"],
    )
    rows = {
        "fixed": mc.make_row(
            "C4", "P2", scored, fixed=fixed_op, label="fixed operating point"
        ),
        "grid": mc.make_row("C4", "P2", scored, label="rule's point"),
    }
    lines = [
        f"## Cross-validation C4 x P2, set={CNN_SET}",
        "",
        f"- training side: {len(names)} sessions (M4_EXPECTED_TRAIN); "
        f"folds by collection day: {', '.join(folds)}",
        *_arch_lines(arch),
        *(
            [
                f"- extra training recordings in every fold: "
                f"{', '.join(d.name for d in x_data)} ({sum(len(d.labels) for d in x_data)} "
                f"windows, {sum(len(d.swallows) for d in x_data)} swallows, "
                f"loss weight {extra_weight:g}){_pos_note(x_data, studio_pos)}"
            ]
            if x_data
            else []
        ),
        f"- CNN trainings: {len(trainer.calls)}; "
        f"time {time.perf_counter() - t_all:.0f} s; max RSS "
        f"{mc.max_rss_kib() / 1048576:.2f} GiB",
        "- training-side cross-validation: optimistic, not a pass / fail number (0053 の 9)",
        "",
        "| point | enter / exit | all: detection | all: false indications / min "
        "| meal: detection | meal: false / min | conditions: detection "
        "| conditions: false / min | positive windows |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, r in rows.items():
        lines.append(
            f"| {r.label} | {r.op.enter:.2f} / {r.op.exit:.2f} | "
            f"{_cells(r.metrics)} | {_cells(r.meal)} | {_cells(r.conds)} | "
            f"{r.positive_windows}/{r.windows} |"
        )
    if tests:
        lines += [
            "",
            "### Test recordings scored by each fold's models (mean of the seeds)",
            "",
            *REC_HEAD,
        ]
        for i, r in enumerate(tests):
            res = []
            for g in folds:
                p = postprocess.ensemble_mean(test_p[(g, i)])
                res.append(recording_metrics(p, r.data, r.false_indications, cfg))
                lines.append(_rec_line(f"fold {g}", r, res[-1]))
            mean = {
                k: float(np.mean([x[k] for x in res]))
                for k in ("indications", "frac_enter", "median_in", "median_out")
            }
            lines.append(
                f"| mean of {len(res)} folds | {r.spec.name} | - | "
                f"{mean['indications']:.2f} (range {min(x['indications'] for x in res)}-"
                f"{max(x['indications'] for x in res)}) | {mean['frac_enter']:.3f} | "
                f"{mean['median_in']:.3f} | {mean['median_out']:.3f} |"
            )
    return lines, rows


def final(root: Path, out: Path, fit=None, score=None, loader=None, extras=(),
          extra_weight: float = 1.0, arch: str = BASE, studio_pos=None) -> list:
    """m4_compare.train_final with the configuration (for a non-base arch,
    train_final_arch with the arch in the config); extras
    (studio.Recording) are added to the training sessions; studio_pos (the
    extras' positive range) is only reported."""
    x_data = [r.data for r in extras]
    if not x_data and arch == BASE:
        raise SystemExit(
            "mfe40 の最終モデルは m4_compare.py --final-model で作ります"
        )
    config = m4_arch.arch_config(variant_config(), arch)
    base = loader or _loader()
    fit, score = _fit_score(arch, fit, score)

    def load(root, names, lr=False):
        d, lrd, info = base(root, names)
        return list(d) + x_data, lrd, info

    lines = (mc.train_final if arch == BASE else train_final_arch)(
        root,
        out,
        config,
        weighted_fit([d.name for d in x_data], extra_weight, fit),
        score,
        load,
    )
    out_lines = [f"## Final model, set={CNN_SET} (experimental)", ""]
    out_lines += _arch_lines(arch)
    if x_data:
        out_lines.append(
            f"- extra training recordings: {', '.join(d.name for d in x_data)} "
            f"({sum(len(d.labels) for d in x_data)} windows, loss weight "
            f"{extra_weight:g}){_pos_note(x_data, studio_pos)}; the training-side "
            "line below counts the M4_EXPECTED_TRAIN sessions only"
        )
    for s in lines[2:]:
        if s.startswith("- `M4-MODEL:"):
            s = "- model: " + s[len("- `M4-MODEL: ") : -1]
        elif s.startswith("- コミット:"):
            continue
        out_lines.append(s)
    if config == fixed_eval.R63_CONFIG:
        digest = mc.sha256_of(Path(out))
        want = fixed_eval.r63_model_sha256()
        out_lines.append(
            f"- R63-MODEL sha256 (0053): {'same' if digest == want else 'different'}"
        )
    return out_lines


def train_final_arch(root: Path, out: Path, config: str, fit, score,
                     loader) -> list:
    """m4_compare.train_final for a config with a non-base arch (m4_arch):
    the same trainings (m4_compare.Trainer, every seed on all training-side
    sessions), saved by m4_arch.save_model, read back by m4_arch.load_model
    and compared (probabilities within 1e-6, identical post-processing
    output). Returns lines of train_final's form (two heading lines, then
    the items, the last one the M4-MODEL line)."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"output exists (not overwritten): {out}")
    cfg = m4_arch.parse_config(config)
    if cfg["arch"] == BASE:
        raise SystemExit("train_final_arch is for a non-base arch")
    root = Path(root)
    listing = mc.list_train(root)
    d_cnn, _, _ = loader(root, listing.train)
    trainer = mc.Trainer(fit, score)
    models = {}
    for s in cfg["seeds"]:
        where = f"final model (all training-side sessions, seed {s})"
        models[s] = (
            trainer.hard if cfg["hard_negative"] else trainer.plain
        )(d_cnn, s, where)
    per_seed = [[trainer.score(models[s], d).prob for d in d_cnn] for s in cfg["seeds"]]
    want = [
        ps[0] if len(ps) == 1 else postprocess.ensemble_mean(ps)
        for ps in zip(*per_seed)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    m4_arch.save_model(out, config, models)
    try:
        loaded = load_model(out)
        if loaded["config"] != config or loaded["arch"] != cfg["arch"]:
            raise SystemExit("the config read back differs from the saved one")
        diff, same = 0.0, True
        for d, p in zip(d_cnn, want):
            q = model_prob(loaded, d.feats.X)
            if len(q):
                diff = max(diff, float(np.max(np.abs(q - p))))
            f = d.feats
            same &= bool(np.array_equal(
                config_mask(cfg, p, f.valid, f.t_start_s),
                config_mask(cfg, q, f.valid, f.t_start_s),
            ))
        if diff > 1e-6 or not same:
            raise SystemExit(
                f"probabilities before / after saving differ by {diff:.3g} "
                f"(1e-6 at most), post-processing identical: {same}"
            )
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    return [
        "# final model (experimental arch)",
        "",
        f"- config: `{config}`",
        f"- training-side sessions: {len(listing.train)} (M4_EXPECTED_TRAIN)",
        f"- file: `{out}` ({out.stat().st_size} bytes)",
        f"- largest probability difference before / after saving: {diff:.3g} "
        "(1e-6 at most); post-processing output: identical",
        f"- `M4-MODEL: path={out.as_posix()} sha256={mc.sha256_of(out)}`",
    ]


def score_models(model_paths: Sequence[Path], specs) -> list:
    """Report lines: each model over each test recording (a model of an
    experimental arch by that arch's network)."""
    lines = ["## Test recordings", "", *REC_HEAD]
    recs = None
    for p in model_paths:
        m = load_model(Path(p))
        if m["cfg"]["kind"] != "cnn" or m["cfg"]["set"] != CNN_SET:
            raise SystemExit(f"mfe40 の CNN のモデルではありません: {p}")
        if recs is None:
            recs = _load_recordings(specs)
        for r in recs:
            prob = model_prob(m, r.data.feats.X)
            res = recording_metrics(prob, r.data, r.false_indications, m["cfg"])
            lines.append(_rec_line(Path(p).name, r, res))
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root", type=Path, help="セッションフォルダの親（data/raw）")
    ap.add_argument("--cv", action="store_true", help="C4 x P2 の交差検証")
    ap.add_argument("--final-model", type=Path, help="最終モデルの出力先")
    ap.add_argument(
        "--extra", action="append", default=[],
        help="学習に足す data/raw/studio の録音の名前（R63-TRAIN-EXTRA の順で全部）",
    )
    ap.add_argument(
        "--extra-weight", type=float, default=1.0,
        help="--extra の窓の損失の重み（既定 1）",
    )
    ap.add_argument(
        "--test", action="append", default=[],
        help="数える data/raw/studio の録音 NAME[@A:B]（参考）。繰り返せる",
    )
    ap.add_argument(
        "--models", type=Path, nargs="+",
        help="学習なしで、このモデルで --test を数える",
    )
    ap.add_argument(
        "--arch", choices=m4_arch.ARCHS, default=BASE,
        help="--cv / --final-model の CNN の構造（m4_arch.py。既定 base = M4 の CNN）",
    )
    ap.add_argument(
        "--studio-pos",
        help="--extra の録音の陽性の窓: 飲み込み t の [t + A, t + B] に中心がある窓 "
             "（A:B 秒。既定 0:1.0。負の A は --studio-pos=-0.25:0.75 のように書く）",
    )
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    studio_pos = None
    if a.studio_pos is not None:
        try:
            studio_pos = studio.parse_pos(a.studio_pos)
        except ValueError as e:
            ap.error(str(e))
        if not a.extra:
            ap.error("--studio-pos は --extra と一緒に使う")
        if studio_pos == studio.DEFAULT_POS_S:
            studio_pos = None
    if a.models is not None:
        if a.cv or a.final_model or a.extra or not a.test or a.arch != BASE:
            ap.error("--models は --test と一緒に、学習なしで使う")
    elif not (a.cv or a.final_model):
        ap.error("--cv か --final-model（または --models）が要る")
    elif a.final_model and not a.extra and a.arch == BASE:
        ap.error("mfe40 の最終モデルは m4_compare.py --final-model で作る")
    if a.extra_weight <= 0:
        ap.error("--extra-weight > 0")
    if a.extra_weight != 1.0 and not a.extra:
        ap.error("--extra-weight は --extra と一緒に使う")
    notes = check_inputs(a.allow_dirty)  # before any data is read
    print("# R63 training (#63, docs/decisions/0053; not the recorded M4 result)\n")
    print("\n".join(notes))
    if a.models is not None:
        specs = recording_specs(a.root, a.test)
        print("\n" + "\n".join(score_models(a.models, specs)), flush=True)
        return
    listing = mc.list_train(a.root)
    fixed_eval.assert_r63_train(listing.train, a.extra)
    extra_paths = studio_dirs(a.root, a.extra)
    specs = recording_specs(a.root, a.test, extra_paths)
    print(f"- config: `{m4_arch.arch_config(variant_config(), a.arch)}`")
    if a.arch != BASE:
        print("\n".join(_arch_lines(a.arch)))
    pos = studio_pos or studio.DEFAULT_POS_S
    extras = _load_recordings([str(p) for p in extra_paths], pos)
    tests = _load_recordings(specs, pos)
    loader = cached_loader(_loader())
    if a.cv:
        lines, _ = cv(
            a.root, loader=loader, extras=extras, tests=tests,
            extra_weight=a.extra_weight, arch=a.arch, studio_pos=studio_pos,
        )
        print("\n" + "\n".join(lines), flush=True)
    if a.final_model:
        print("\n" + "\n".join(final(
            a.root, a.final_model, loader=loader, extras=extras,
            extra_weight=a.extra_weight, arch=a.arch, studio_pos=studio_pos,
        )), flush=True)
        if tests:
            print("\n" + "\n".join(score_models([a.final_model], specs)))


if __name__ == "__main__":
    main()
