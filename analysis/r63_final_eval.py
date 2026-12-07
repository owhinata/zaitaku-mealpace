"""R63 の候補（t4mm、m4-t4mm-4）の新しい評価側を 1 回だけ採点する（Issue #63、
docs/decisions/0053 の 6.3。ホップ 0.1 秒の定義は docs/decisions/0055 の 5 の D1〜D8）。

使い方: python analysis/r63_final_eval.py <root> <評価側のセッションの名前>

  引数は root と、評価側のセッションの名前（0053 の R63-EVAL と並びまで同じ。1 本）。
  構成・閾値・後処理・記録の範囲を選ぶ引数は無い。再実行の引数も無い。

m4_final_eval.py（0041）の検査と出力の形を流用し、定数を R63 にした入口。0041 の
2〜7 の定義（記録の範囲は o start から、装置と PC の一致、切り分け、FEAT は使わない、
prob の内訳はしない）をそのまま当てる。読み込み・範囲・一致・切り分けの関数は
m4_final_eval のものをそのまま呼ぶ（数え方は evaluate.event_metrics のまま）。
違い（0053 の 6.1・6.3）:
  - 評価側は 1 本（fixed_eval.R63_EXPECTED_EVAL と引数の完全一致）。
    evaluate.aggregate（MIN_SESSIONS = 3）を通さず、セッションの数字を出す。
  - 構成と重みは 0053 の R63-CONFIG・R63-MODEL、meta.json の candidate が r63。
  - 印は docs/log/r63-final-63.txt。
  - 合格線との比較の箇所に「評価側は 1 本で、docs/evaluation.md の 3 セッション
    以上を満たしていない。数字の幅が広い」と書く。
ホップ 0.1 秒の読み替え（0055 の 5。後処理の構成は 0053 の R63-POST）:
  - D7 meta.json と H 行の hop_ms 100・variant h100m3・mean_n 3・led_hold_ms 1900・
    candidate r63（meta.json）・m4_config・重みの sha256・rpc false・FEAT 82 次元・
    code_sha256、detect.csv の隣の窓の差はちょうど 100 ms。
  - D3 陽性の窓の塊を間隔 0.15 秒（0.1 × 1.5）と 0.375 秒（0.25 × 1.5）の両方で作り、
    塊の集合（それぞれの塊の最初と最後の窓）が違えば数字を出さずに止まる。同じなら
    塊から数えるものはすべて同じなので、数え方は evaluate.event_metrics のまま
    （evaluate.py は装置に配るファイルなので変えない）。
  - D5 D 行の prob に直近 3 窓の因果的な平均（postprocess.causal_mean）を当て、
    PostStepper(hop_s=0.1) と post_mask(hop_s=0.1) が違えば止まる。装置の positive
    との不一致・丸めの候補（平均の後の値）・led（LedStepper(hold_ms=1900)）は数える。
  - D6 塊の長さ = 窓の数 × 0.1 秒。
  - 期間（0055 の 6 の 2・3。印の前、git だけ）: 0053 の今の R63-EVAL-WINDOW の行を
    入れたコミットの committer の時刻 < from、セッションの始まり（フォルダ名を
    +09:00 で読む）≥ from で日が to 以下。

手順（前の手順で止まったら、後の手順に進まない）:
  1 実行前の検査（データを 1 つも開かない）: git、0037・0041・0053・0055 が追跡されて
    いて機械が読む行が一致、評価側の窓・一覧・手順・R63-POST が未定（0053 の仮の文）
    か R63-POST が 0055 の値でなければ止まる、assert_r63_eval（引数の一覧）、期間
    （git の committer の時刻とフォルダ名）、印が無い、依存、重みの sha256、手元の
    code_sha256。
  2 対象のフォルダの確かめ（lstat と realpath だけ。中は開かない）。シンボリック
    リンクでないこと、学習側（M4-TRAIN と data/raw/studio の R63-TRAIN-EXTRA）・
    M4 の評価側と実体が重ならないこと。
  3 印 docs/log/r63-final-63.txt を O_EXCL で排他作成し、書き込み・fsync・close
    （親のディレクトリも fsync）の後に次へ進む。印は、この後の手順で止まっても
    消さない。
  4 読み込みと検査（印の後、数字を出す前。全部済むまで何も出さない）。
  5 報告（標準出力に Markdown。最後に「完了:」の行）。

ファイルに書くのは印だけ。報告に波形、特徴量（FEAT）の値と集計、個々の窓の
prob・行の中身は出さない。印の後に止まったときは、標準エラーに「未完了:」の
行だけを出す（値・行の中身・例外のメッセージ・トレースバックを出さない）。
"""

from __future__ import annotations
import argparse, json, os, sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import evaluate, features_np, fixed_eval, m4_compare, m4_infer, train_eval
import evaluate_detector as ed
import m4_final_eval as mfe

Stop = mfe.Stop  # 読み込みの関数（m4_final_eval）が投げるものと同じ

# --- 定数（0053。評価側を開く前に固定。実行時に 0053 と照合） ---
DECISIONS = ("0037", "0041", "0053", "0055")
VARIANT_DECISION = "docs/decisions/0055-hop-100ms-mean3-for-r63-eval.md"
# 0053 の R63-EVAL-PROC の値は 0041 の M4-EVAL-PROC と同じ中身（名前だけ R63）
PROC_VALUE = mfe.PROC_LINE[len(mfe.PROC_PREFIX) :].strip()
CANDIDATE = "r63"
SUBJECT, COND, FW = mfe.SUBJECT, mfe.COND, mfe.FW
WINDOW_MS = mfe.WINDOW_MS
# 装置の後処理の構成（0055 の 2・D7。0053 の R63-POST の値と照らす）
VARIANT = "h100m3"
HOP_MS = 100
HOP_S = HOP_MS / 1000  # 0.1（装置の detector.py と同じ式）
MEAN = "causal"
MEAN_N = 3
LED_HOLD_MS = 1900
POST_EXPECTED = dict(
    variant=VARIANT, hop_ms=HOP_MS, mean=MEAN, mean_n=MEAN_N, led_hold_ms=LED_HOLD_MS
)
# D3: 塊を比べるもう一方の間隔の元のホップ（0.25 × 1.5 = 0.375 秒）
REF_HOP_S = evaluate.HOP_S
EVAL_TZ = "+09:00"  # フォルダ名を読む時差（0055 の 6 の 3）
WINDOW_LINE_PREFIX = "R63-EVAL-WINDOW: "
M4_HOP_S = evaluate.HOP_S  # M2・M4 のホップ（0.25 秒）
HOP_NOTE = (
    f"ホップが M2・M4（{M4_HOP_S} 秒）と違う（R63 の評価は {HOP_S} 秒。docs/decisions/0055）。"
    "同じ定義では並ばない"
)
D1_NOTE = (
    f"窓 1.0 秒・ホップ {HOP_S} 秒では、`[t − 0.5, t + 1.5]` に中心が入りうる窓は 20 個"
    f"（ホップ {M4_HOP_S} 秒では 8 個）。同じ確率でも検出の機会は増える（docs/decisions/0055 の D1）"
)
PASS_DETECTION_RATE = mfe.PASS_DETECTION_RATE  # docs/evaluation.md 29 行目を当てる
PASS_FP_PER_MIN = mfe.PASS_FP_PER_MIN
ONE_SESSION_NOTE = (
    "評価側は 1 本で、docs/evaluation.md の 3 セッション以上を満たしていない。"
    "数字の幅が広い（docs/decisions/0053 の 6.1。記録した逸脱）"
)
COMPLETE_LINE = "完了: 報告はここまで（r63_final_eval.py が最後まで走った）"
MARKER_HEAD = (
    "# #63 R63 の候補の新しい評価側の採点の印（docs/decisions/0053 の 6.3）。"
    "この印があれば analysis/r63_final_eval.py は止まる"
)
# M4 の評価側の数字（0041 の結果の本文から写した。テストで本文と照らす）
M4_REF = dict(det="0.957", tp=199, n=208, fp_rate="1.25", fp=70, min="56.00")


def _repo() -> Path:
    return fixed_eval.REPO_ROOT


def _now() -> datetime:
    return datetime.now().astimezone()


# --- 1 実行前の検査（データを 1 つも開かない） ---


@dataclass(frozen=True)
class Pre:
    commit: str  # HEAD の 40 桁
    cfg: dict  # m4_infer.parse_config(R63_CONFIG)（arch=t4mm を読む）
    model_sha256: str
    code_sha256: str  # 手元の DEPLOY_FILES の code_sha256
    names: tuple  # R63_EXPECTED_EVAL（1 本）


def check_decisions() -> None:
    if not fixed_eval.m4_lines_match(mfe._tracked_text(fixed_eval.M4_DECISION)):
        raise Stop(
            f"{fixed_eval.M4_DECISION} の M4- の行が fixed_eval.py の定数と一致しません"
        )
    if mfe.proc_lines(mfe._tracked_text(mfe.PROC_DECISION)) != [mfe.PROC_LINE]:
        raise Stop(
            f"{mfe.PROC_DECISION} の {mfe.PROC_PREFIX} の行が m4_final_eval.py の"
            " PROC_LINE と一致しません"
        )
    if not fixed_eval.r63_lines_match(mfe._tracked_text(fixed_eval.R63_DECISION)):
        raise Stop(
            f"{fixed_eval.R63_DECISION} の R63- の行が fixed_eval.py の定数と一致しません"
        )
    mfe._tracked_text(VARIANT_DECISION)


def check_pending() -> None:
    """評価側の窓・一覧・手順が未定（0053 の仮の文）の間は、評価側を開かずに止まる。"""
    pending = fixed_eval.r63_eval_pending()
    if pending:
        raise Stop(
            f"{fixed_eval.R63_DECISION} の評価側の窓・一覧・手順がまだ未定です"
            f"（{', '.join(pending)}）"
        )
    if fixed_eval.R63_EVAL_PROC != PROC_VALUE:
        raise Stop(
            "fixed_eval.R63_EVAL_PROC が 0041 の M4-EVAL-PROC の値と一致しません"
            "（0053 の 6.3: 同じ中身で名前だけ R63）"
        )
    if getattr(fixed_eval, "R63_POST", None) is None:
        raise Stop(f"{fixed_eval.R63_DECISION} の R63-POST がまだ未定です（R63_POST）")
    try:
        post = fixed_eval.r63_post()
    except (SystemExit, ValueError):
        raise Stop("fixed_eval.R63_POST の形が違います") from None
    if post != POST_EXPECTED:
        raise Stop(
            "fixed_eval.R63_POST が 0055 の 2・D7 の値（h100m3、ホップ 100 ms、直近 3 窓の"
            "因果的な平均、緑の保持 1900 ms）と違います"
        )


def window_line() -> str:
    """0053 にあるべき今の R63-EVAL-WINDOW の行（fixed_eval の定数から）。"""
    lines = [
        ln for ln in fixed_eval.r63_expected_lines() if ln.startswith(WINDOW_LINE_PREFIX)
    ]
    if len(lines) != 1:
        raise Stop("R63-EVAL-WINDOW の行をちょうど 1 つ作れません")
    return lines[0]


def check_period(names: Sequence[str]) -> None:
    """0055 の 6 の 2・3（印の前。git とフォルダ名だけを読み、評価側を開かない）。
    (a) 0053 の今の R63-EVAL-WINDOW の行を入れたコミット（git log -1 -S）の
    committer の時刻（時差つき）< from、(b) セッションの始まり（フォルダ名を +09:00 の
    時刻として読む）≥ from で、日が to 以下（fixed_eval.r63_in_eval_window）。
    比べるのは時差つきの datetime どうし。"""
    if fixed_eval.R63_EVAL_TZ != EVAL_TZ:
        raise Stop(
            f"fixed_eval.R63_EVAL_TZ が {EVAL_TZ} ではありません（フォルダ名は PC の"
            "現地時刻 +09:00。0055 の 6 の 3）"
        )
    start = fixed_eval.r63_eval_from_dt()
    if start is None or start.utcoffset() is None:
        raise Stop("R63-EVAL-WINDOW の from を時差つきの時刻にできません")
    line = window_line()
    out = train_eval._git(
        "log", "-1", "--format=%cI", f"-S{line}", "--", fixed_eval.R63_DECISION
    )
    if out is None:
        raise Stop("git log でコミットの時刻を取れません（0055 の 6 の 2）")
    text = out.strip()
    if not text:
        raise Stop(
            f"{fixed_eval.R63_DECISION} の今の R63-EVAL-WINDOW の行を入れたコミットが"
            "見つかりません（0055 の 6 の 2）"
        )
    try:
        committed = datetime.fromisoformat(text)
    except ValueError:
        raise Stop("コミットの時刻（%cI）を読めません（0055 の 6 の 2）") from None
    if committed.tzinfo is None or committed.utcoffset() is None:
        raise Stop("コミットの時刻（%cI）に時差がありません（0055 の 6 の 2）")
    if not committed < start:
        raise Stop(
            "R63-EVAL-WINDOW の行を入れたコミットの時刻が from 以降です"
            "（0055 の 6 の 2: コミットの時刻 < from）"
        )
    for n in names:
        try:
            inside = fixed_eval.r63_in_eval_window(n)
        except ValueError:
            raise Stop("R63-EVAL-WINDOW が未定です") from None
        if not inside:
            raise Stop(
                f"評価側のセッションの始まり（フォルダ名、{EVAL_TZ}）が期間"
                f"（from 以上、to の日まで）の外です: {n}（0055 の 5.1 の 10・6 の 3）"
            )


def check_eval_list(names: Sequence[str]) -> tuple:
    try:
        fixed_eval.assert_r63_eval(names)
    except SystemExit as e:
        raise Stop(str(e)) from None
    return tuple(names)


def marker_path() -> Path:
    return _repo() / fixed_eval.R63_MARKER


def check_marker() -> None:
    p = marker_path()
    if p.exists() or p.is_symlink():
        raise Stop(
            f"印 {fixed_eval.R63_MARKER} があります。評価側は採点済み（または採点を始めた"
            "実行がある）ので、採点し直しません（0053 の 6.3・0041 の 6）"
        )


def check_model() -> tuple:
    """(cfg, 重みの sha256)。cfg は t4mm を読める m4_infer.parse_config で。"""
    try:
        cfg = m4_infer.parse_config(fixed_eval.R63_CONFIG)
    except ValueError:
        raise Stop("fixed_eval.R63_CONFIG の形が違います") from None
    if cfg["post"] != "hyst" or cfg["kind"] != "cnn" or cfg.get("arch") != "t4mm":
        raise Stop("fixed_eval.R63_CONFIG が後処理 hyst の CNN（t4mm）ではありません")
    try:
        fields = dict(p.split("=", 1) for p in fixed_eval.R63_MODEL.split(" "))
    except ValueError:
        fields = {}
    if set(fields) != {"path", "sha256"}:
        raise Stop("fixed_eval.R63_MODEL の形が違います")
    try:
        got = m4_infer.sha256_file(_repo() / fields["path"])
    except OSError:
        raise Stop(f"重みのファイル {fields['path']} を読めません") from None
    if got != fields["sha256"]:
        raise Stop(
            f"重みのファイル {fields['path']} の sha256 が {fixed_eval.R63_DECISION}"
            " の R63-MODEL と違います"
        )
    return cfg, fields["sha256"]


def _overlaps(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def check_overlap(root: Path, names: Sequence[str]) -> None:
    """2。評価側のフォルダの実体（realpath）が、学習側（M4-TRAIN の名前の
    root/名前、root/studio と R63-TRAIN-EXTRA の root/studio/名前）・M4 の評価側の
    実体と重ならないこと。パスの解決だけで、中は開かない。"""
    root = Path(root)
    studio = root / fixed_eval.R63_STUDIO_DIR
    others = [("学習側 M4-TRAIN", root / n) for n in fixed_eval.M4_EXPECTED_TRAIN or ()]
    others += [("M4 の評価側 M4-EVAL", root / n) for n in fixed_eval.M4_EXPECTED_EVAL or ()]
    others.append(("学習側 data/raw/studio", studio))
    others += [("学習側 R63-TRAIN-EXTRA", studio / n) for n in fixed_eval.R63_TRAIN_EXTRA]
    real_root = Path(os.path.realpath(root))
    for n in names:
        r = Path(os.path.realpath(root / n))
        if r.parent != real_root:
            raise Stop(f"評価側のフォルダの実体が root の直下にありません: {n}")
        for what, p in others:
            if _overlaps(r, Path(os.path.realpath(p))):
                raise Stop(f"評価側のフォルダの実体が{what}と重なります: {n}")


def preflight(root: Path, names: Sequence[str]) -> Pre:
    """1・2。"""
    mfe.check_git()
    check_decisions()
    check_pending()
    names = check_eval_list(names)
    check_period(names)
    check_marker()
    mfe.check_dependencies()
    cfg, model_sha = check_model()
    code = mfe.local_code_sha256()
    head = (train_eval._git("rev-parse", "HEAD") or "").strip()
    if len(head) != 40:
        raise Stop("HEAD のコミットを取れません")
    mfe.check_folders(root, names)
    check_overlap(root, names)
    return Pre(
        commit=head, cfg=cfg, model_sha256=model_sha, code_sha256=code, names=names
    )


# --- 3 印 ---


def marker_text(started: str, commit: str, command: str, names) -> str:
    return (
        f"{MARKER_HEAD}\n"
        f"started: {started}\n"
        f"commit: {commit}\n"
        f"decisions: {' '.join(DECISIONS)}\n"
        f"command: {command}\n"
        f"sessions: {' '.join(names)}\n"
    )


def write_marker(path: Path, text: str) -> Path:
    """m4_final_eval.write_marker と同じ形（印の名前だけ R63）。固定のパスに排他
    作成し、書き込み・fsync・close（親も fsync）の後に戻る。失敗したら評価側を
    開かずに止まる（作成した印は消さない）。"""
    path = Path(path)
    name = fixed_eval.R63_MARKER
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise Stop(
            f"印 {name} が既にあります（別の実行が作った）。評価側は開いていません"
        ) from None
    except OSError as e:
        raise Stop(
            f"印 {name} を作れません（評価側は開いていません。{type(e).__name__}）"
        ) from None
    try:
        try:
            data = text.encode("utf-8")
            while data:
                n = os.write(fd, data)
                data = data[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError as e:
        raise Stop(
            f"印 {name} の書き込みに失敗しました（印は消していません。"
            f"評価側は開いていません。{type(e).__name__}）"
        ) from None
    return path


# --- 4 読み込みと検査 ---


def _int_eq(v, want: int) -> bool:
    return mfe._num(v) and v == want  # _num は真偽を数に入れない


def load_meta(session_dir: Path, pre: Pre) -> dict:
    """m4_final_eval.load_meta と同じ照合を R63 の値で（candidate を足す）。
    0055 の D7: meta.json と H 行（unoq_detector.header）の hop_ms 100・variant・
    mean_n・led_hold_ms・m4_config・重みの sha256・rpc false・FEAT 82 次元・
    code_sha256。candidate は meta.json だけ（H 行に candidate の鍵は無い。
    tools/record.py）。診断はキーの名前と条件だけ。"""
    name = session_dir.name
    path = session_dir / "meta.json"
    try:
        with mfe._open_text(path) as f:
            meta = json.load(f)
    except OSError:
        raise Stop(f"{mfe._where(name, 'meta.json')}: 開けない") from None
    except ValueError:
        raise Stop(f"{mfe._where(name, 'meta.json')}: JSON として読めない") from None
    if not isinstance(meta, dict):
        raise Stop(f"{mfe._where(name, 'meta.json')}: オブジェクトではない")

    def need(key: str, ok: bool, cond: str) -> None:
        if not ok:
            raise Stop(f"{mfe._where(name, 'meta.json')} キー {key}: {cond}")

    need("subject", meta.get("subject") == SUBJECT, f"{SUBJECT} ではない")
    need("cond", meta.get("cond") == COND, f"{COND} ではない")
    need("fw", meta.get("fw") == FW, f"{FW} ではない")
    need("candidate", meta.get("candidate") == CANDIDATE, f"{CANDIDATE} ではない")
    need(
        "m4_config",
        meta.get("m4_config") == fixed_eval.R63_CONFIG,
        "0053 の R63-CONFIG と違う",
    )
    model = meta.get("model")
    need(
        "model.sha256",
        isinstance(model, dict) and model.get("sha256") == pre.model_sha256,
        "0053 の R63-MODEL の sha256 と違う",
    )
    need(
        "feature_set",
        meta.get("feature_set") == features_np.FEAT82_SET,
        f"{features_np.FEAT82_SET} ではない（FEAT が無効）",
    )
    need(
        "feature_names",
        meta.get("feature_names") == list(features_np.FEAT82_NAMES),
        "features_np.FEAT82_NAMES と違う",
    )
    need("rpc", meta.get("rpc") is False, "false ではない")
    need(
        "window_ms",
        mfe._num(meta.get("window_ms")) and meta.get("window_ms") == WINDOW_MS,
        f"{WINDOW_MS} ではない",
    )
    need("hop_ms", _int_eq(meta.get("hop_ms"), HOP_MS), f"{HOP_MS} ではない（0055 の D7）")
    need("variant", meta.get("variant") == VARIANT, f"{VARIANT} ではない（0055 の D7）")
    need("mean_n", _int_eq(meta.get("mean_n"), MEAN_N), f"{MEAN_N} ではない（0055 の D7）")
    need(
        "led_hold_ms",
        _int_eq(meta.get("led_hold_ms"), LED_HOLD_MS),
        f"{LED_HOLD_MS} ではない（0055 の D7）",
    )
    ud = meta.get("unoq_detector")
    header = ud.get("header") if isinstance(ud, dict) else None
    need("unoq_detector.header", isinstance(header, dict), "オブジェクトではない")
    code = header.get("code_sha256")
    need("unoq_detector.header.code_sha256", isinstance(code, str), "文字列ではない")
    need(
        "unoq_detector.header.code_sha256",
        code == pre.code_sha256,
        "手元の DEPLOY_FILES の code_sha256 と違う",
    )
    # H 行（0055 の D7。鍵の名前は device/unoq/detector.py の header）
    h = "unoq_detector.header."
    need(h + "hop_ms", _int_eq(header.get("hop_ms"), HOP_MS), f"{HOP_MS} ではない（0055 の D7）")
    need(h + "variant", header.get("variant") == VARIANT, f"{VARIANT} ではない（0055 の D7）")
    need(h + "mean_n", _int_eq(header.get("mean_n"), MEAN_N), f"{MEAN_N} ではない（0055 の D7）")
    need(
        h + "led_hold_ms",
        _int_eq(header.get("led_hold_ms"), LED_HOLD_MS),
        f"{LED_HOLD_MS} ではない（0055 の D7）",
    )
    need(
        h + "m4_config",
        header.get("m4_config") == fixed_eval.R63_CONFIG,
        "0053 の R63-CONFIG と違う",
    )
    need(
        h + "model_sha256",
        header.get("model_sha256") == pre.model_sha256,
        "0053 の R63-MODEL の sha256 と違う",
    )
    need(h + "rpc", header.get("rpc") is False, "false ではない")
    need(
        h + "feature_set",
        header.get("feature_set") == features_np.FEAT82_SET,
        f"{features_np.FEAT82_SET} ではない（FEAT が無効）",
    )
    need(
        h + "feature_names",
        header.get("feature_names") == list(features_np.FEAT82_NAMES),
        "features_np.FEAT82_NAMES と違う",
    )
    return meta


@dataclass(eq=False)
class Result:
    root: Path
    pre: Pre
    session: object  # m4_final_eval.Loaded
    metrics: dict  # evaluate.event_metrics（範囲の内。aggregate は通さない）
    confusion: dict  # tp・fn・fp（evaluate.aggregate と同じ定義。TN は無い）
    always: dict
    pos_windows: int
    all_windows: int
    agree: dict
    parts: dict
    runs_d3: dict  # D3: 0.15 秒と 0.375 秒でまとめた塊の数と、塊の集合の差（0）


def run_keys(windows: Sequence[float], hop_s: float) -> set:
    """塊の集合（それぞれの塊の最初と最後の窓の開始時刻）。塊は
    evaluate_detector._runs（間隔 hop_s × 1.5 以下）。"""
    return {(r[0], r[-1]) for r in ed._runs(windows, hop_s=hop_s)}


def check_runs(name: str, windows: Sequence[float], what: str) -> dict:
    """0055 の D3。0.15 秒（HOP_S × 1.5）と 0.375 秒（REF_HOP_S × 1.5）で作った
    塊の集合が 1 つでも違えば止まる（数字を出さない）。"""
    a, b = run_keys(windows, HOP_S), run_keys(windows, REF_HOP_S)
    diff = len(a ^ b)
    if diff:
        raise Stop(
            f"{name}: {what}の塊の集合が、間隔 0.15 秒と 0.375 秒で違う（0055 の D3）"
        )
    return {"runs_015": len(a), "runs_0375": len(b), "diff": diff}


def confusion_of(m: dict) -> dict:
    """evaluate.aggregate の confusion と同じ定義（イベント単位）。"""
    return {
        "tp": m["detected"],
        "fn": m["swallows"] - m["detected"],
        "fp": m["false_positive_runs"],
        "tn": None,
    }


def score(root: Path, pre: Pre, stage: list) -> Result:
    """4。stage[0] に今の段の名前を入れる（例外の報告に使う）。"""
    root = Path(root)
    if len(pre.names) != fixed_eval.R63_EVAL_N:
        raise Stop("評価側の本数が R63_EVAL_N と違う")
    d = root / pre.names[0]
    stage[0] = "4 の 1（meta.json）"
    meta = load_meta(d, pre)
    stage[0] = "4 の 2（events.csv）"
    ev = mfe.load_events(d)
    stage[0] = "4 の 3〜5（detect.csv・feat.csv・記録の範囲）"
    s = mfe.load_session(d, meta, ev, hop_ms=HOP_MS)
    sc = s.scored
    stage[0] = "4 の 5（陽性の窓の塊。0055 の D3）"
    runs_d3 = check_runs(sc.name, sc.positive_windows(), "陽性の窓")
    # 常時陽性の参考値の塊（範囲の内の全窓）も同じ規則で確かめる
    check_runs(sc.name, sc.all_windows(), "範囲の内の全窓")
    stage[0] = "4 の 5（evaluate.event_metrics）"
    # 塊の集合が 0.15 秒と 0.375 秒で同じなので、間隔 0.375 秒の event_metrics の
    # 数は 0.15 秒の数と同じ（0055 の D3）
    m = evaluate.event_metrics(sc.swallows, sc.positive_windows(), sc.duration_s, sc.t0_s)
    always = evaluate.event_metrics(sc.swallows, sc.all_windows(), sc.duration_s, sc.t0_s)
    stage[0] = "4 の 6（装置と PC の一致・誤検出の内訳）"
    agree = mfe.agreement(
        s.full, pre.cfg, hop_s=HOP_S, mean_n=MEAN_N, led_hold_ms=LED_HOLD_MS
    )
    parts = mfe.breakdown(sc, s.info, m, hop_s=HOP_S)
    return Result(
        root=root,
        pre=pre,
        session=s,
        metrics=m,
        confusion=confusion_of(m),
        always=always,
        pos_windows=len(sc.positive_windows()),
        all_windows=len(sc.rows),
        agree=agree,
        parts=parts,
        runs_d3=runs_d3,
    )


# --- 5 報告（計算済みの値の書式だけ） ---

_rate, _per_min, _meets = mfe._rate, mfe._per_min, mfe._meets
_sum_line, _len_text, _meta_num = mfe._sum_line, mfe._len_text, mfe._meta_num


def header_lines(root: Path, pre: Pre, command: str) -> list:
    """印の後、検査の前に標準出力に出す実行の条件（数字の結果は入れない）。"""
    return [
        "# R63 の候補（t4mm、m4-t4mm-4）: 新しい評価側の採点（1 回だけ。#63、docs/decisions/0053）",
        "",
        "## 実行の条件",
        "",
        f"- 実行: `{command}`",
        f"- コミット: {pre.commit}",
        f"- 印: `{fixed_eval.R63_MARKER}`（作成してから評価側を開いた）",
        f"- 手順と定義: {fixed_eval.R63_DECISION}（候補・評価側・1 回だけ）、"
        f"{mfe.PROC_DECISION}（記録の範囲・出す数字・切り分け。R63 にそのまま当てる）、"
        f"{VARIANT_DECISION}（ホップ 0.1 秒の定義 D1〜D8・期間）",
        f"- `R63-EVAL-PROC: {fixed_eval.R63_EVAL_PROC}`",
        f"- 構成: `R63-CONFIG: {fixed_eval.R63_CONFIG}`",
        f"- 重み: `R63-MODEL: {fixed_eval.R63_MODEL}`",
        f"- 後処理の構成: `R63-POST: {fixed_eval.R63_POST}`",
        f"- 期間: `{window_line()}`（行を入れたコミットの時刻 < from ≤ セッションの始まり。0055 の 6）",
        f"- 手元の `code_sha256`（`{mfe.DEPLOY_LIST}`）: `{pre.code_sha256}`",
        f"- 対象（`R63-EVAL`）: {', '.join(pre.names)}",
        "",
    ]


def format_report(r: Result) -> str:
    s = r.session
    d, m, cm = s.scored, r.metrics, r.confusion
    det, fp = m["detection_rate"], m["false_positives_per_min"]
    conv = "あり" if d.conv else "なし"
    out = [
        "## 評価に使ったセッション（1）",
        "",
        f"記録の範囲は `o start` から（0041 の 2）。採点に入れる窓は開始が `o start` 以上。窓 {evaluate.WINDOW_S} 秒 / ホップ {HOP_S} 秒、"
        "数え方は docs/evaluation.md と docs/decisions/0011（ホップの読み替えは docs/decisions/0055 の D1〜D8）、終わりは docs/decisions/0021。"
        "採点したのは装置の `positive`（直近 3 窓の平均の後の後処理の出力。`prob` の列は平均の前の値。0055 の D4）。",
        "",
        f"- 陽性の窓の塊（0055 の D3）: 間隔 {HOP_S * 1.5:.2f} 秒以下でまとめた塊 {r.runs_d3['runs_015']} 個、"
        f"{REF_HOP_S * 1.5:.3f} 秒以下でまとめた塊 {r.runs_d3['runs_0375']} 個、塊の集合の差 {r.runs_d3['diff']}"
        "（それぞれの塊の最初と最後の窓で比べた。差が 1 つでもあれば数字を出さずに止まる）。",
        "",
        "| セッション | 収集日 | 会話 | `s` | 検出 | 検出率 | 誤検出（回） | 非嚥下（分） | 誤検出率（回/分） "
        "| 陽性窓 / 全窓（範囲の内） | `o start` より前の窓 | FEAT に無い窓 | `marker_offset_shift_max_ms` |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        f"| {d.name} | {d.day} | {conv} | {m['swallows']} | {m['detected']} "
        f"| {_rate(det)} | {m['false_positive_runs']} | {m['non_swallow_min']:.2f} "
        f"| {_per_min(fp)} | {r.pos_windows} / {r.all_windows} "
        f"| {s.n_before} | {s.full.feat_missing} | {_meta_num(d.meta.get('marker_offset_shift_max_ms'))} |",
        "",
        "## セッションの数字（`evaluate.aggregate` は通さない。評価側は 1 本。docs/decisions/0053 の 6.1）",
        "",
        f"- 検出率: {_rate(det)}（{m['detected']}/{m['swallows']}）",
        f"- 誤検出率: {_per_min(fp)} 回/分（{m['false_positive_runs']} 回 / {m['non_swallow_min']:.2f} 分）",
        f"- 評価に使ったセッション: {d.name}",
        "",
        "混同行列（イベント単位。TN は定義できないので出さない）:",
        "",
        "| | 陽性と出た | 陽性と出なかった |",
        "|---|---|---|",
        f"| 嚥下 | TP {cm['tp']} | FN {cm['fn']} |",
        f"| 非嚥下区間 | FP {cm['fp']}（回） | — |",
        "",
        "## 合格線との比較（docs/evaluation.md 29 行目の合格線を R63 に当てる。docs/decisions/0053）",
        "",
        f"- 検出率 {_rate(det)}（合格線 {PASS_DETECTION_RATE:.2f} 以上）: "
        f"{_meets(None if det is None else det >= PASS_DETECTION_RATE)}",
        f"- 誤検出率 {_per_min(fp)} 回/分（合格線 {PASS_FP_PER_MIN:.1f} 回/分以下）: "
        f"{_meets(None if fp is None else fp <= PASS_FP_PER_MIN)}",
        f"- {ONE_SESSION_NOTE}",
        "",
        "## 参考値（docs/decisions/0011「既知の弱点」）",
        "",
        f"- 常時陽性の場合（範囲の内の全窓を陽性にした場合）: {_sum_line(r.always)}",
        f"- 陽性窓の割合（範囲の内の陽性窓 ÷ 全窓）: "
        f"{_rate(r.pos_windows / r.all_windows if r.all_windows else None)}（{r.pos_windows}/{r.all_windows}）",
        f"- 評価側の収集日: 1 日、会話{conv}の 1 本（0037 の 1「2 日以上」は R63 では当てない。0053 の 6.1）",
        "",
    ]
    a = r.agree
    out += [
        "## 装置と PC の一致（全窓。`o start` より前の窓を含む）",
        "",
        f"PC の再計算は、D 行の `prob` に直近 {MEAN_N} 窓の因果的な平均（`postprocess.causal_mean`）を当てた値 q で、"
        f"`postprocess.PostStepper(hop_s={HOP_S})` を窓ごとに回した出力（`step(q, True, k × {HOP_S})`。装置の `Detector.step` と同じ呼び方。"
        "閾値と不応期は `m4_infer.parse_config(R63-CONFIG)` の値）。"
        f"`post_mask(hop_s={HOP_S})` の一括の出力と一致することを確かめてから比べた（0055 の D5）。"
        "採点は装置の `positive` で行った（評価の数字は装置の出力）。",
        "",
        f"| セッション | 窓 | `positive` 装置 1 / PC 0 | 装置 0 / PC 1 | 丸めの候補の窓 | `led` の不一致（`LedStepper(hold_ms={LED_HOLD_MS})`） "
        f"| `led` の不一致（`evaluate_detector.led_mismatch`、保持 {LED_HOLD_MS} ms） |",
        "|---|---|---|---|---|---|---|",
        f"| {d.name} | {a['windows']} | {a['dev1_pc0']} | {a['dev0_pc1']} | {a['round_candidates']} "
        f"| {a['led_stepper']} | {a['led_states']} |",
        "",
        f"- 丸めの候補の窓: 平均の後の値 q で `|q − {r.pre.cfg['enter']:.2f}|` か `|q − {r.pre.cfg['exit']:.2f}|` が {mfe.ROUND_TOL_TEXT} 以下の窓"
        "（`prob` は 9 桁の有効数字で書かれているので比較が変わりうる。状態は後の窓に伝わりうる）。不一致の原因は断定しない。",
        "- `led` の行: LED は嚥下の「目安」で、評価には使わない（docs/decisions/0018）。不一致は止めずに数だけを出す。",
        "",
    ]
    out += _breakdown_lines(r)
    out += _compare_lines(r)
    out += _note_lines()
    return "\n".join(out)


def _breakdown_lines(r: Result) -> list:
    p, d = r.parts, r.session.scored
    conv = "会話あり" if d.conv else "会話なし"
    lo, hi = ed.COUGH_LINK_S
    c = p["cough"]
    return [
        "## 届かなかった場合の切り分け（0041 の 5 の定義をそのまま当てる。満たす・満たさないによらず出す）",
        "",
        f"### 誤検出の主分類（`m4_compare.classify_run`。0038 の学習側の内訳と同じ定義。{r.metrics['false_positive_runs']} 回）",
        "",
        f"| 主分類 | {d.name}（{conv}） |",
        "|---|---|",
        *(
            f"| {m4_compare.FP_CAT_LABEL[k]} | {p['main'][k]} |"
            for k in m4_compare.FP_CATS
        ),
        "",
        "副表（重複あり。「動作に付くもの」の塊で、範囲にあるマーカーの種類ごとの塊の数）: "
        + "、".join(f"`{lb}` {p['sub'][lb]}" for lb in m4_compare.MOTION_MARKERS),
        "",
        "### 条件別（会話の有無）",
        "",
        f"- {conv}（評価側は 1 本なので、もう一方の条件の数字は無い）: {_sum_line(r.metrics)}",
        "- R63 の学習側 CV の数字は出していない（docs/decisions/0053 の 9。任意で、合否に使わない）。",
        "",
        "### 嚥下の直後の延びと塊の長さ（集計だけ）",
        "",
        f"- 主分類「{m4_compare.FP_CAT_LABEL['after']}」: {p['main']['after']} 回",
        f"- 陽性の塊の長さ（窓の数 × {HOP_S} 秒。0055 の D6）。「嚥下を含む塊」は窓の中心が `s` の `[t − 0.5, t + 1.5]` に入る窓を 1 つ以上含む塊、"
        "「誤検出の塊」は誤検出に数えた塊（両方に入る塊がある）:",
        f"  - 嚥下を含む塊: {_len_text(p['len_with_s'])}",
        f"  - 誤検出の塊: {_len_text(p['len_fp'])}",
        "",
        f"### `c` に紐づく誤検出の塊（`evaluate_detector.cough_linked`。M2 と同じ定義。塊の最初の窓の中心 − t_c が [{lo:+.1f}, {hi:+.1f}] 秒）",
        "",
        f"- `c` {c['coughs']} 回、紐づく塊 {c['linked_runs']} / 誤検出の塊 {c['fp_runs']}、紐づく塊が 1 つ以上ある `c` "
        f"{c['coughs_with_run']}/{c['coughs']}",
        "",
        "### 見逃し（FN）",
        "",
        f"- 見逃した `s` {p['missed']} 回のうち、`[t − {mfe.FN_NEAR_S:.1f}, t + {mfe.FN_NEAR_S:.1f}]` 秒に中心がある陽性窓（範囲の内の装置の `positive`）が"
        f"ある: {p['missed_near']}、無い: {p['missed'] - p['missed_near']}。`prob` を使った見逃しの内訳は出さない（0041 の 5）。",
        "",
        "### 装置と PC の差",
        "",
        "- 上の「装置と PC の一致」の数。候補の重みでの再生モードの一致（学習用 `meal` の `throat.wav` を装置の `detector.py --replay` に流した照合。"
        "plan #63 のステップ 6）は docs/log の #63 の節。",
        "- 取り込み口（学習用の録音の経路と装置の ALSA）の差は調べない（FEAT を使わない。0041 の 5）。",
        "",
    ]


def _compare_lines(r: Result) -> list:
    m = r.metrics
    return [
        "## M4 と並べる（同じ手順。docs/decisions/0041 の結果・0042）",
        "",
        "| | M4（0041・0042） | R63 の候補（この採点） |",
        "|---|---|---|",
        "| 構成 | CNN `mfe40`（base）種 0・1・2 の平均、ヒステリシス 0.85/0.65＋不応期 0.5 秒（0038） "
        "| CNN `mfe40`（`t4mm`）種 0・1・2 の平均、直近 3 窓の確率の平均、ヒステリシス 0.85/0.65＋不応期 0.5 秒（0053・0055） |",
        f"| ホップ | {M4_HOP_S} 秒 | {HOP_S} 秒（`h100m3`、LED の目安の緑の保持 {LED_HOLD_MS} ms。0055） |",
        "| 学習側 | 26 本（`M4-TRAIN`） | 26 本（`M4-TRAIN`）＋ AudioStudio の録音 6 本（`R63-TRAIN-EXTRA`） |",
        "| 評価側 | `meal` 4 本・3 収集日 | `meal` 1 本・1 収集日 |",
        "| `s` の決まり | 0023 | 0023 |",
        f"| 検出率 | {M4_REF['det']}（{M4_REF['tp']}/{M4_REF['n']}） | {_rate(m['detection_rate'])}（{m['detected']}/{m['swallows']}） |",
        f"| 誤検出率 | {M4_REF['fp_rate']} 回/分 | {_per_min(m['false_positives_per_min'])} 回/分 |",
        "| 合格線 | 85% / 1 回/分 | 85% / 1 回/分 |",
        "",
        "- 採点の手順は同じ（0041 の 2〜7: 記録の範囲は `o start` から、採点するのは装置の `positive`、数え方は docs/evaluation.md と 0011）。"
        "評価側のセッションは別で、本数も違う（4 本 / 1 本）。",
        f"- {HOP_NOTE}。",
        f"- {ONE_SESSION_NOTE}",
        "",
    ]


def _note_lines() -> list:
    return [
        "## 注記",
        "",
        "- `s` は押せた嚥下だけ（docs/decisions/0023「数字の読み方」）。打ち忘れ・打ち遅れの向きと大きさは確定できない。",
        "- ALSA・USB・arecord の中の測れない固定の遅れ（125 ms 程度までの推測）は補正していない。窓の時刻は実際より少し遅い側に刻まれる（0037 の追記 10/29）。",
        "- `events.csv` の `t_ms` は PC の受信時刻を `offset` で装置の時計に直した値（`marker_offset_shift_max_ms` は上の表。補正しない）。",
        "- 記録の範囲の始まりは `o start`（0041 の 2）。装置の後処理と LED（目安）の状態は最初の窓から続いていて、`o start` より前の窓の状態の持ち越しは補正していない。",
        "- FEAT は使っていない（0041 の 5。`feat.csv` は時刻の 2 列だけを読んだ）。",
        "- LED は嚥下の「目安」で、評価には使わない（docs/decisions/0018）。",
        "- 評価側は 1 本で、数字の幅が広い（docs/decisions/0053 の 6.1）。",
        f"- {D1_NOTE}。",
        "- 評価側の採点は 1 回だけ（印）。この後に構成・閾値・後処理を変えない（docs/decisions/0053）。",
        "",
    ]


# --- 実行 ---


def run(
    root: Path,
    names: Sequence[str],
    command: str | None = None,
    out=None,
    err=None,
    _sink: list | None = None,
) -> int:
    """1〜5。終了コード（0 = 完了、1 = 止まった）。_sink は合成データの
    テストが Result を受け取るためだけの口。"""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    root = Path(root)
    names = list(names)
    command = command or f"python analysis/r63_final_eval.py {root} {' '.join(names)}"
    try:
        pre = preflight(root, names)
        started = _now().isoformat(timespec="seconds")
        write_marker(
            marker_path(), marker_text(started, pre.commit, command, pre.names)
        )
    except Stop as e:
        mfe._safe_flush(out)
        mfe._incomplete(err, f"{e}（印の前。評価側は開いていない）")
        return 1
    stage = ["3 の後（実行の条件の書き出し）"]
    try:
        print("\n".join(header_lines(root, pre, command)), file=out, flush=True)
        stage[0] = "4"
        result = score(root, pre, stage)
        stage[0] = "5（報告の書式）"
        text = format_report(result)
        stage[0] = "5（報告の書き出し）"
        if _sink is not None:
            _sink.append(result)
        print(text, file=out)
        print(COMPLETE_LINE, file=out, flush=True)
    except Stop as e:
        mfe._safe_flush(out)
        mfe._incomplete(err, str(e))
        return 1
    except (Exception, SystemExit) as e:  # noqa: BLE001 メッセージ・トレースバックを出さない
        mfe._safe_flush(out)
        mfe._incomplete(err, f"{stage[0]}（{type(e).__name__}）")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("root", type=Path, help="セッションフォルダの親（data/raw）")
    ap.add_argument(
        "sessions", nargs="+", help="評価側のセッションの名前（0053 の R63-EVAL と同じ。1 本）"
    )
    a = ap.parse_args(argv)
    sys.exit(
        run(
            a.root,
            a.sessions,
            f"python analysis/r63_final_eval.py {a.root} {' '.join(a.sessions)}",
        )
    )


if __name__ == "__main__":
    main()
