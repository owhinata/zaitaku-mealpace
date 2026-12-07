"""M3 の評価側の固定の一覧と、それを学習側に入れない検査（#40、docs/decisions/0034）。

0034 の FINAL-TRAIN・FINAL-EVAL と同じ一覧（final_eval.py が実行時に 0034 と照合する）。
後日 data/raw/ にセッションを足しても、0034 の評価側の 7 本は学習側・交差検証に
入れない（評価側を見た後に構成・後処理・種を比べ直す経路を止める）。
train_eval.py（--throat）・compare.py・visualize.py から読むので、標準ライブラリの
ほかは読み込まない（M1 の経路に torch・librosa を入れない）。

M4（#46、docs/decisions/0037）の定数と検査も置く。M4 は日付の境
（M4_EVAL_FROM）と名前の固定の一覧で分け、M3 の評価側の 7 本は M4 では学習側
（M4_TRAIN_M3）。
M3 の一覧と検査（上の 3 つと assert_fixed_eval_not_in・marker_note）は変えない。
M4 の検査を呼ぶのは #45（assert_m4_train）と #49（assert_m4_eval・M4_MARKER）の
入口。ここでは名前だけを見て、データを開かない。

M4 の構成（#45、docs/decisions/0038）の機械が読む行の定数 M4_CONFIG・M4_MODEL と
照合の関数も置く（ステップ 1 では None。値は 0038 と同じコミットで入れる）。

R63（#63、docs/decisions/0053）の機械が読む行の定数 R63_*、照合の関数と学習側の
検査（assert_r63_train）、評価側の検査（assert_r63_eval。採点の入口
r63_final_eval.py が使う）も置く。M4 の定数・検査は変えない。
"""

from __future__ import annotations
from pathlib import Path
from typing import Sequence

DECISION = "docs/decisions/0034-throat-mic-final-eval-cnn-judgment.md"
EXPECTED_TRAIN = (
    "20261011-100847_self_quiet",
    "20261011-101644_self_water",
    "20261011-102354_self_talk",
    "20261011-102854_self_saliva",
    "20261011-103352_self_neck",
    "20261011-103912_self_water",
    "20261011-104408_self_cough",
    "20261011-202238_self_quiet",
    "20261011-202730_self_water",
    "20261011-203152_self_talk",
    "20261011-203631_self_saliva",
    "20261011-204057_self_neck",
    "20261011-204526_self_water",
    "20261011-204956_self_cough",
)
EXPECTED_EVAL = (
    "20261012-191826_self_quiet",
    "20261012-192531_self_water",
    "20261012-193001_self_talk",
    "20261012-193459_self_saliva",
    "20261012-193929_self_neck",
    "20261012-194417_self_water",
    "20261012-194854_self_cough",
)
MARKER = "docs/log/m3-final-40.txt"  # 固定のパス（実行日によらない）
# 文書・印のパスはここを基準にする
REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER_NOTE = (
    f"- 評価側は採点済み（印 `{MARKER}` あり。docs/decisions/0034）。"
    "この実行は学習側だけ。"
)


def assert_fixed_eval_not_in(train_names: Sequence[str]) -> None:
    """0034 の評価側の 7 本（EXPECTED_EVAL）のどれかが学習側にあれば止まる。
    分割の直後、データを読む前に呼ぶ（咽喉マイクの経路だけ。M1 には当てない）。"""
    hit = [n for n in train_names if n in set(EXPECTED_EVAL)]
    if hit:
        raise SystemExit(
            f"{DECISION} の評価側（FINAL-EVAL）のセッションが学習側に入っています: "
            f"{', '.join(hit)}。M3 の評価側は学習・交差検証に使わない"
        )


def marker_note() -> str | None:
    """印があれば、報告の冒頭に出す 1 行。"""
    p = REPO_ROOT / MARKER
    return MARKER_NOTE if p.exists() or p.is_symlink() else None


# --- M4（#46、docs/decisions/0037）。M4 のどの性能の数字も見る前に固定 ---
M4_DECISION = "docs/decisions/0037-m4-split-and-recording-plan.md"
# 日付はフォルダ名の先頭 8 桁で比べる（人の決定 10/24 の日程）
M4_TRAIN_CUTOFF = "20261028"  # 学習用の記録の締め（この日の終わりまで）
M4_EVAL_FROM = "20261029"  # 評価側の収集日の窓の初日（人の決定 10/29 で 11/01 から前倒し。0037 の追記）
M4_EVAL_TO = "20261101"  # 評価側の打ち切り（この日の終わりまで。人の決定 10/29 で 11/04 から前倒し。0037 の追記）
# M3 の 21 本。M3 の評価側だった 7 本も M4 では学習側（0037 の 2）
M4_TRAIN_M3 = EXPECTED_TRAIN + EXPECTED_EVAL
# 学習用の記録の締め（2026-10-28）の後、#45 が 0038 を固定する前に名前を入れた
# （2026-10-28。M4 のどの性能の数字も見ていない時点。0037 の追記）。M3 の 21 本と
# 学習用 meal 5 本（10/25・10/26・10/27 ×2・10/28。採否は人、docs/log/2026-10-25〜28.md）
M4_EXPECTED_TRAIN: tuple | None = M4_TRAIN_M3 + (
    "20261025-200807_self_meal",
    "20261026-190244_self_meal",
    "20261027-144545_self_meal",
    "20261027-203815_self_meal",
    "20261028-193716_self_meal",
)
# 評価用の記録の打ち切り（2026-11-01）と採否の後、#49 が評価側を開く前に名前を入れた
# （2026-11-01。M4 のどの性能の数字も見ていない時点。0037 の追記）。評価用 meal 4 本
# （10/30・10/31 ×2・11/1。採否は人、docs/log/2026-10-30〜11-01.md）
M4_EXPECTED_EVAL: tuple | None = (
    "20261030-201124_self_meal",
    "20261031-145803_self_meal",
    "20261031-195410_self_meal",
    "20261101-134412_self_meal",
)
M4_MARKER = "docs/log/m4-final-49.txt"  # 固定のパス。作るのは #49 の入口
M4_MARKER_NOTE = (
    f"- M4 の評価側は採点済み（印 `{M4_MARKER}` あり。docs/decisions/0037）。"
)
# 0037 の M4- の行で、一覧がまだ無い（None）ときに書いてある文
M4_TRAIN_PENDING = "（学習用の記録の締めの後に追記）"
M4_EVAL_PENDING = "（評価用の記録の打ち切りと採否の後に追記）"


def _day(name: str) -> str:
    """フォルダ名の先頭 8 桁（収集日）。日付の形でなければ止まる。"""
    d = name[:8]
    if len(d) != 8 or not d.isdigit():
        raise SystemExit(f"{M4_DECISION}: 日付で始まらない名前です: {name}")
    return d


def _dash(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def assert_m4_train(train_names: Sequence[str]) -> None:
    """M4 の学習側の一覧の検査（0037 の 2・3・7）。名前だけを見る。

    次のどれかで止まる: (i) 日付が M4_TRAIN_CUTOFF より後の名前がある、
    (ii) M4_EXPECTED_EVAL の名前がある、(iii) M4_TRAIN_M3 の 21 本が全部
    そろっていない、(iv) M4_EXPECTED_TRAIN が入っていて、一覧と一致しない。
    """
    names = list(train_names)
    late = [n for n in names if _day(n) > M4_TRAIN_CUTOFF]
    if late:
        raise SystemExit(
            f"{M4_DECISION} の学習用の記録の締め（{_dash(M4_TRAIN_CUTOFF)}）"
            f"より後のセッションが学習側に入っています: {', '.join(late)}"
        )
    if M4_EXPECTED_EVAL is not None:
        hit = [n for n in names if n in set(M4_EXPECTED_EVAL)]
        if hit:
            raise SystemExit(
                f"{M4_DECISION} の評価側（M4-EVAL）のセッションが学習側に"
                f"入っています: {', '.join(hit)}"
            )
    missing = [n for n in M4_TRAIN_M3 if n not in set(names)]
    if missing:
        raise SystemExit(
            f"{M4_DECISION} の学習側に M3 の 21 本がそろっていません。"
            f"無いもの: {', '.join(missing)}"
        )
    if M4_EXPECTED_TRAIN is not None and sorted(names) != sorted(
        M4_EXPECTED_TRAIN
    ):
        raise SystemExit(
            f"学習側の一覧が {M4_DECISION} の M4-TRAIN と一致しません。\n"
            "一覧: " + " ".join(sorted(names)) + "\n"
            "M4-TRAIN: " + " ".join(sorted(M4_EXPECTED_TRAIN))
        )


def assert_m4_eval(eval_names: Sequence[str]) -> None:
    """M4 の評価側の一覧の検査（0037 の 1・5・7）。名前だけを見る。

    次のどれかで止まる: (i) M4_EXPECTED_EVAL が None（一覧の追記の前に評価側を
    開かせない）、(ii) 一覧と一致しない、(iii) 日付が窓
    （M4_EVAL_FROM〜M4_EVAL_TO）の外、(iv) 3 本未満。収集日の数（2 日以上）は
    止める条件にせず、報告の注記に回す（0037 の 1）。
    """
    names = list(eval_names)
    if M4_EXPECTED_EVAL is None:
        raise SystemExit(
            f"{M4_DECISION} の評価側の一覧（M4-EVAL）がまだありません。"
            "評価用の記録の打ち切りと採否の後に追記してから開く"
        )
    if sorted(names) != sorted(M4_EXPECTED_EVAL):
        raise SystemExit(
            f"評価側の一覧が {M4_DECISION} の M4-EVAL と一致しません。\n"
            "一覧: " + " ".join(sorted(names)) + "\n"
            "M4-EVAL: " + " ".join(sorted(M4_EXPECTED_EVAL))
        )
    out = [n for n in names if not M4_EVAL_FROM <= _day(n) <= M4_EVAL_TO]
    if out:
        raise SystemExit(
            f"{M4_DECISION} の評価側の窓（{_dash(M4_EVAL_FROM)}〜"
            f"{_dash(M4_EVAL_TO)}）の外のセッションがあります: {', '.join(out)}"
        )
    if len(names) < 3:
        raise SystemExit(
            f"{M4_DECISION} の評価側が {len(names)} 本です（3 本以上が要る。"
            "docs/evaluation.md）"
        )


def m4_expected_lines() -> list:
    """0037 にあるべき M4- の行（この順）。"""
    train = M4_TRAIN_PENDING
    if M4_EXPECTED_TRAIN is not None:
        train = " ".join(M4_EXPECTED_TRAIN)
    ev = M4_EVAL_PENDING
    if M4_EXPECTED_EVAL is not None:
        ev = " ".join(M4_EXPECTED_EVAL)
    return [
        f"M4-EVAL-WINDOW: from={_dash(M4_EVAL_FROM)} to={_dash(M4_EVAL_TO)}",
        f"M4-TRAIN-CUTOFF: {_dash(M4_TRAIN_CUTOFF)}",
        f"M4-TRAIN: {train}",
        f"M4-EVAL: {ev}",
    ]


def m4_lines_match(decision_text: str) -> bool:
    """0037 の本文の M4- で始まる行が、定数と一字一句一致するか。

    0034 の FINAL- の照合（final_eval.check_decision）と同じ読み方: 各行の
    前後の空白を除き、M4- で始まる行を順に並べて比べる。
    """
    got = [
        s.strip()
        for s in decision_text.splitlines()
        if s.strip().startswith("M4-")
    ]
    return got == m4_expected_lines()


# --- M4 の構成（#45、docs/decisions/0038）。0038 の機械が読む行と一字一句同じ ---
M4_CONFIG_DECISION = "docs/decisions/0038-m4-detector-config.md"
# 0038 の M4-CONFIG: の値の部分（ステップ 2。本番の報告の候補の表の C4 × P2 の行。
# 規則が選んだのは P4 で、人が 2026-10-29 に P2 に変えた。0038 の決定 2）
M4_CONFIG: str | None = (
    "set=mfe40 classifier=cnn seeds=0,1,2 hard_negative=none post=hyst"
    " threshold=- enter=0.85 exit=0.65 cap_s=none refractory_s=0.5"
)
# 0038 の M4-MODEL: の値の部分（ステップ 3 で path=… sha256=…）
# 0038 の M4-MODEL: の値の部分（ステップ 3。2026-10-29 の --final-model の報告）
M4_MODEL: str | None = (
    "path=analysis/models/m4-0038.npz"
    " sha256=c786086f069c55c55b27eea860963c3c950c04b728fe65d52bc35a7a4a806d90"
)
M4_CONFIG_PENDING = "（ステップ 2 で追記）"
M4_MODEL_PENDING = "（ステップ 3 で追記）"
M4_CONFIG_PREFIXES = ("M4-CONFIG:", "M4-MODEL:")


def m4_config_expected_lines() -> list:
    """0038 にあるべき M4-CONFIG・M4-MODEL の行（この順）。"""
    return [
        f"M4-CONFIG: {M4_CONFIG if M4_CONFIG is not None else M4_CONFIG_PENDING}",
        f"M4-MODEL: {M4_MODEL if M4_MODEL is not None else M4_MODEL_PENDING}",
    ]


def m4_config_lines_match(decision_text: str) -> bool:
    """0038 の本文の M4-CONFIG: / M4-MODEL: で始まる行が、定数と一字一句一致
    するか（m4_lines_match と同じ読み方）。"""
    got = [
        s.strip()
        for s in decision_text.splitlines()
        if s.strip().startswith(M4_CONFIG_PREFIXES)
    ]
    return got == m4_config_expected_lines()


def m4_config_file_matches() -> bool:
    """リポジトリの 0038 が無ければ偽。あれば m4_config_lines_match。"""
    p = REPO_ROOT / M4_CONFIG_DECISION
    if not p.is_file():
        return False
    return m4_config_lines_match(p.read_text(encoding="utf-8"))


def m4_marker_note() -> str | None:
    """M4 の印があれば、報告の冒頭に出す 1 行（出すのは #45 の入口）。"""
    p = REPO_ROOT / M4_MARKER
    return M4_MARKER_NOTE if p.exists() or p.is_symlink() else None


# --- R63（#63、docs/decisions/0053）。0053 の R63- の行と一字一句同じ ---
# M4 の定数・検査は変えない。R63 の学習側 = M4-TRAIN（M4_EXPECTED_TRAIN）＋
# AudioStudio の録音 R63_TRAIN_EXTRA（data/raw/studio/<名前>/）。
R63_DECISION = "docs/decisions/0053-r63-t4mm-candidate-and-new-eval.md"
R63_TRAIN_BASE = "M4-TRAIN"  # 0053 の R63-TRAIN-BASE（0037 の M4-TRAIN をそのまま参照）
# 足す 6 本。並びは xiao-esp32s3 の -4 の学習の --extra の順（0053 の追記 2026-12-06）
R63_TRAIN_EXTRA: tuple = (
    "20261128-135739",
    "20261128-205045",
    "20261129-202857",
    "20261130-134451",
    "20261128-163923",
    "20261128-164543",
)
R63_TRAIN_CUTOFF = "20261130"  # 6 本の最後の日（この日の終わりまで）
R63_STUDIO_DIR = "studio"  # data/raw の直下の AudioStudio の録音の置き場（0053 の 2）
R63_CONFIG = (
    "set=mfe40 classifier=cnn seeds=0,1,2 hard_negative=none post=hyst"
    " threshold=- enter=0.85 exit=0.65 cap_s=none refractory_s=0.5 arch=t4mm"
)
R63_MODEL = (
    "path=analysis/models/m4-t4mm-4.npz"
    " sha256=f4483423636ddeef00159e97245208e9ed6c454b41e27805171cce375a9d0a35"
)
# 装置の後処理の構成（docs/decisions/0055 の 2・6。0053 の R63-POST の行）。
# ホップ 100 ms、直近 3 窓の確率の因果的な平均、緑の保持 1900 ms。record.py と
# unoq_session_check.py が --candidate r63 で読む（r63_post()）。
R63_POST = "variant=h100m3 hop_ms=100 mean=causal mean_n=3 led_hold_ms=1900"
# 評価側（0053 の 6、0055 の 6）。期間は R63_EVAL_FROM（日 YYYYMMDD）・
# R63_EVAL_FROM_TIME（HH:MM）・R63_EVAL_TZ の時刻から R63_EVAL_TO の日の終わりまで。
# None の間は 0053 の仮の文。日単位の検査（assert_r63_train の (iv)・assert_r63_eval）は
# R63_EVAL_FROM の日を使い、時刻の検査は r63_in_eval_window。
R63_EVAL_FROM: str | None = "20261207"
R63_EVAL_FROM_TIME: str | None = "18:40"
R63_EVAL_TZ = "+09:00"
R63_EVAL_TO: str | None = "20261210"
R63_EXPECTED_EVAL: tuple | None = ("20261207-191734_self_meal",)
R63_EVAL_PROC: str | None = (
    "range=o-start windows=start>=o-start device-agree=poststepper,ledstepper"
    " breakdown=classify_run,cough_linked,fn_near3s,run_length feat=unused prob-breakdown=none"
)
R63_MARKER = "docs/log/r63-final-63.txt"  # 固定のパス。作るのは採点の入口（ステップ 9）
R63_EVAL_WINDOW_PENDING = "（0055 で追記）"
R63_EVAL_PENDING = "（評価用の記録の採否の後に追記）"
R63_EVAL_PROC_PENDING = "（ステップ 7 で追記）"


def r63_expected_lines() -> list:
    """0053 にあるべき R63- の行（この順）。"""
    if not r63_eval_window_pending():
        window = (
            f"from={_dash(R63_EVAL_FROM)}T{R63_EVAL_FROM_TIME}{R63_EVAL_TZ}"
            f" to={_dash(R63_EVAL_TO)}"
        )
    else:
        window = R63_EVAL_WINDOW_PENDING
    ev = R63_EVAL_PENDING
    if R63_EXPECTED_EVAL is not None:
        ev = " ".join(R63_EXPECTED_EVAL)
    proc = R63_EVAL_PROC if R63_EVAL_PROC is not None else R63_EVAL_PROC_PENDING
    return [
        f"R63-TRAIN-BASE: {R63_TRAIN_BASE}",
        f"R63-TRAIN-EXTRA: {' '.join(R63_TRAIN_EXTRA)}",
        f"R63-TRAIN-CUTOFF: {_dash(R63_TRAIN_CUTOFF)}",
        f"R63-CONFIG: {R63_CONFIG}",
        f"R63-MODEL: {R63_MODEL}",
        f"R63-POST: {R63_POST}",
        f"R63-EVAL-WINDOW: {window}",
        f"R63-EVAL: {ev}",
        f"R63-EVAL-PROC: {proc}",
    ]


def r63_lines_match(decision_text: str) -> bool:
    """0053 の本文の R63- で始まる行が、定数と一字一句一致するか
    （m4_lines_match と同じ読み方）。"""
    got = [
        s.strip()
        for s in decision_text.splitlines()
        if s.strip().startswith("R63-")
    ]
    return got == r63_expected_lines()


def r63_file_matches() -> bool:
    """リポジトリの 0053 が無ければ偽。あれば r63_lines_match。"""
    p = REPO_ROOT / R63_DECISION
    if not p.is_file():
        return False
    return r63_lines_match(p.read_text(encoding="utf-8"))


def r63_model_path() -> Path:
    """R63_MODEL の path=（リポジトリの根からの相対）の実際のパス。"""
    return REPO_ROOT / R63_MODEL.split(" ")[0][len("path=") :]


def r63_model_sha256() -> str:
    return R63_MODEL.split(" ")[1][len("sha256=") :]


def r63_post() -> dict:
    """R63_POST の値（variant は str、hop_ms・mean_n・led_hold_ms は int、mean は str）。"""
    kv = dict(f.split("=", 1) for f in R63_POST.split(" "))
    if set(kv) != {"variant", "hop_ms", "mean", "mean_n", "led_hold_ms"}:
        raise SystemExit(f"{R63_DECISION}: R63-POST の鍵が違います: {R63_POST}")
    return {
        "variant": kv["variant"],
        "hop_ms": int(kv["hop_ms"]),
        "mean": kv["mean"],
        "mean_n": int(kv["mean_n"]),
        "led_hold_ms": int(kv["led_hold_ms"]),
    }


def r63_eval_window_pending() -> bool:
    """期間（R63-EVAL-WINDOW）が未定か（from の日・時刻・to のどれかが None）。"""
    return R63_EVAL_FROM is None or R63_EVAL_FROM_TIME is None or R63_EVAL_TO is None


def _tz(tz: str):
    import datetime as _dt

    sign = -1 if tz[0] == "-" else 1
    hh, mm = tz[1:].split(":")
    return _dt.timezone(sign * _dt.timedelta(hours=int(hh), minutes=int(mm)))


def r63_eval_from_dt():
    """期間の始まり（時差つきの datetime、分まで）。未定なら None。"""
    import datetime as _dt

    if r63_eval_window_pending():
        return None
    hh, mm = R63_EVAL_FROM_TIME.split(":")
    return _dt.datetime(
        int(R63_EVAL_FROM[:4]), int(R63_EVAL_FROM[4:6]), int(R63_EVAL_FROM[6:]),
        int(hh), int(mm), tzinfo=_tz(R63_EVAL_TZ),
    )


def r63_session_start(name: str):
    """フォルダ名の YYYYMMDD-HHMMSS を R63_EVAL_TZ（+09:00。record.py が PC の現地時刻で
    付ける）の時刻として読む（0055 の 6 の 3）。形が違えば None。"""
    import datetime as _dt

    stamp = name[:15]
    if not (
        len(stamp) == 15
        and stamp[:8].isdigit()
        and stamp[8] == "-"
        and stamp[9:].isdigit()
        and (len(name) == 15 or name[15] == "_")
    ):
        return None
    try:
        t = _dt.datetime.strptime(stamp, "%Y%m%d-%H%M%S")
    except ValueError:
        return None
    return t.replace(tzinfo=_tz(R63_EVAL_TZ))


def r63_in_eval_window(name: str) -> bool:
    """セッションの始まり ≥ from（分まで、時差つき）かつ、始まりの日 ≤ to（0055 の 5.1 の 10・6）。
    期間が未定なら ValueError（呼ぶ側が「期間が未定」として扱う）。名前の形が違えば偽。"""
    start = r63_eval_from_dt()
    if start is None:
        raise ValueError("R63-EVAL-WINDOW が未定")
    t = r63_session_start(name)
    if t is None:
        return False
    return t >= start and t.strftime("%Y%m%d") <= R63_EVAL_TO


def assert_r63_train(train_names: Sequence[str], extra_names: Sequence[str]) -> None:
    """R63 の学習側の一覧の検査（0053 の 1・6）。名前だけを見る。

    train_names は M4 の学習側（m4_compare.list_train。assert_m4_train を通った
    もの）、extra_names は足す AudioStudio の録音の名前（与えた順）。次のどれかで
    止まる: (i) extra_names が R63_TRAIN_EXTRA と並びまで一致しない、(ii) 日付が
    R63_TRAIN_CUTOFF より後の名前がある、(iii) M4_EXPECTED_EVAL・R63_EXPECTED_EVAL の
    名前がある、(iv) R63_EVAL_FROM が入っていて、その日以降の名前がある。
    評価側の窓と一覧が未定（None）の間は (iii) の R63 の分と (iv) を当てない
    （0037 の未定の間と同じ。足す名前は R63_TRAIN_EXTRA に限るので、締めより後は入らない）。"""
    extra = list(extra_names)
    if tuple(extra) != R63_TRAIN_EXTRA:
        raise SystemExit(
            f"--extra が {R63_DECISION} の R63-TRAIN-EXTRA と一致しません（名前と並び）。\n"
            "与えた: " + (" ".join(extra) or "（なし）") + "\n"
            "R63-TRAIN-EXTRA: " + " ".join(R63_TRAIN_EXTRA)
        )
    names = list(train_names) + extra
    late = [n for n in names if _day(n) > R63_TRAIN_CUTOFF]
    if late:
        raise SystemExit(
            f"{R63_DECISION} の学習の締め（{_dash(R63_TRAIN_CUTOFF)}）より後の名前が"
            f"学習側にあります: {', '.join(late)}"
        )
    ev = set(M4_EXPECTED_EVAL or ()) | set(R63_EXPECTED_EVAL or ())
    hit = [n for n in names if n in ev]
    if hit:
        raise SystemExit(
            f"評価側（M4-EVAL / R63-EVAL）の名前が R63 の学習側に入っています: {', '.join(hit)}"
        )
    if R63_EVAL_FROM is not None:
        inside = [n for n in names if _day(n) >= R63_EVAL_FROM]
        if inside:
            raise SystemExit(
                f"{R63_DECISION} の評価側の窓（{_dash(R63_EVAL_FROM)} から）の名前が"
                f"学習側にあります: {', '.join(inside)}"
            )


# R63 の評価側は 1 本（0053 の 6.1。docs/evaluation.md 21 行目からの記録した逸脱）
R63_EVAL_N = 1
R63_EVAL_SUFFIX = "_self_meal"


def r63_eval_pending() -> list:
    """評価側の定数のうち、まだ None（0053 の仮の文）のものの名前。"""
    return [
        k
        for k in (
            "R63_EVAL_FROM",
            "R63_EVAL_FROM_TIME",
            "R63_EVAL_TO",
            "R63_EXPECTED_EVAL",
            "R63_EVAL_PROC",
        )
        if globals()[k] is None
    ]


def assert_r63_eval(eval_names: Sequence[str]) -> None:
    """R63 の評価側の一覧の検査（0053 の 6）。名前だけを見て、データを開かない。

    次のどれかで止まる: (i) 評価側の窓・一覧・手順の定数に None（0053 の仮の文）が
    ある、(ii) eval_names が R63_EXPECTED_EVAL と並びまで一致しない、(iii) 本数が
    R63_EVAL_N（1）でない、(iv) self の meal の名前でない、(v) 日付が窓
    （R63_EVAL_FROM〜R63_EVAL_TO）の外、窓の初日が学習の締め以前、(vi) M4 の学習側・
    評価側・R63 の足す録音の名前がある。"""
    names = list(eval_names)
    pending = r63_eval_pending()
    if pending:
        raise SystemExit(
            f"{R63_DECISION} の評価側の窓・一覧・手順（R63-EVAL-WINDOW・R63-EVAL・"
            f"R63-EVAL-PROC）がまだ未定です（{', '.join(pending)}）。埋めてから開く"
        )
    if tuple(names) != tuple(R63_EXPECTED_EVAL):
        raise SystemExit(
            f"評価側の一覧が {R63_DECISION} の R63-EVAL と一致しません（名前と並び）。\n"
            "与えた: " + (" ".join(names) or "（なし）") + "\n"
            "R63-EVAL: " + " ".join(R63_EXPECTED_EVAL)
        )
    if len(names) != R63_EVAL_N:
        raise SystemExit(
            f"{R63_DECISION} の評価側は {R63_EVAL_N} 本です（{len(names)} 本）"
        )
    bad = [n for n in names if not n.endswith(R63_EVAL_SUFFIX)]
    if bad:
        raise SystemExit(
            f"{R63_DECISION} の評価側は self の meal です: {', '.join(bad)}"
        )
    if not R63_EVAL_FROM > R63_TRAIN_CUTOFF or not R63_EVAL_FROM <= R63_EVAL_TO:
        raise SystemExit(
            f"{R63_DECISION} の評価側の窓（{_dash(R63_EVAL_FROM)}〜{_dash(R63_EVAL_TO)}）が"
            f"学習の締め（{_dash(R63_TRAIN_CUTOFF)}）の後の正しい範囲ではありません"
        )
    out = [n for n in names if not R63_EVAL_FROM <= _day(n) <= R63_EVAL_TO]
    if out:
        raise SystemExit(
            f"{R63_DECISION} の評価側の窓（{_dash(R63_EVAL_FROM)}〜"
            f"{_dash(R63_EVAL_TO)}）の外のセッションがあります: {', '.join(out)}"
        )
    train = set(M4_EXPECTED_TRAIN or ()) | set(M4_EXPECTED_EVAL or ()) | set(
        R63_TRAIN_EXTRA
    )
    hit = [n for n in names if n in train]
    if hit:
        raise SystemExit(
            f"M4 の学習側・評価側か R63 の足す録音の名前が R63 の評価側にあります: {', '.join(hit)}"
        )
