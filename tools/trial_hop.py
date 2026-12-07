#!/usr/bin/env python3
"""ホップ 100 ms と確率の移動平均の装置での試し（Issue #64、docs/decisions/0054。
試用ブランチ trial/hop-100ms だけ。評価ではない）。

使い方（ワークツリーの root から。main の .venv の python）:
  ../zaitaku-mealpace/.venv/bin/python tools/trial_hop.py live h100m3 [--seconds N]
  ../zaitaku-mealpace/.venv/bin/python tools/trial_hop.py replay \\
      ../zaitaku-mealpace/data/raw/<学習用 meal> --variant h100m3

変種は 3 つだけ（0054 決定 2）: h250（ホップ 250 ms、平均しない）、h100m2（100 ms、
直近 2 窓の平均）、h100m3（100 ms、直近 3 窓の平均）。重みはどれも m4-t4mm-4.npz と
0053 の R63-CONFIG・R63-MODEL の sha256（tools/record.py の expected_unoq("r63")）。

live: UNO Q の自動起動の検出器（zaitaku-detector.service）が止まっていることを確かめ、
  ~/zaitaku-mealpace-trial/ の detector.py を --live --standalone --trial で起動する
  （ssh。flock の下、timeout で N 秒、既定 3600 秒）。止め方は Ctrl-C か N 秒の
  SIGTERM。service は止めも起こしもしない（動いていれば止めるコマンドを示して終わる）。
  UNO Q の端末（標準エラー）に出るのは、始めの変種の行と、処理時間の集計の行
  （60 秒ごとと終わり）だけ。目安の数は数えない・出さない。
replay: 0037 の M4-TRAIN の学習用 meal の throat.wav を検出器の --replay --no-rpc
  --trial に流し、PC の再計算（同じホップの格子・移動平均・後処理・LED）と比べる
  （装置と PC の計算の一致の確かめ。0054 決定 6 の I5）。中を開く前に、パスと親が
  シンボリックリンクでないこと、親が main のチェックアウトの data/raw/ と同じこと、
  meta.json・throat.wav がリンクでない普通のファイルであることを確かめ、続けて
  unoq_replay_check.check_target で M4-TRAIN の名前だけを通す。表示は集計だけ
  （窓の数、prob の差の最大、positive・led の不一致の数、装置の proc_ms）。

配る先は ~/zaitaku-mealpace-trial/ だけ（cmake --build build-unoq-trial --target
deploy-unoq-trial）。R63 の評価の配置には ssh の文字列を組み立てない。ファイルを
書かない（PC にも UNO Q にも）。tools/record.py・tools/unoq_replay_check.py は変えず、
定数と関数を読むだけ。
"""

from __future__ import annotations
import argparse, os, re, shlex, stat, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

import record
import unoq_replay_check as urc

# UNO Q の上の試しのディレクトリ（ホームからの相対。0054 決定 1・7）
TRIAL_DIR = "zaitaku-mealpace-trial"
REMOTE_DIR = "~/" + TRIAL_DIR
# 変種 → (ホップ ms, 平均する窓の数)。device/unoq/detector.py の TRIAL_VARIANTS と
# 同じ（テストで確かめる）
VARIANTS = {"h250": (250, 1), "h100m2": (100, 2), "h100m3": (100, 3)}
TRIAL_MODEL = "m4-t4mm-4.npz"
CANDIDATE = "r63"
DEFAULT_SECONDS = 3600
MAX_SECONDS = 6 * 3600
# 0018 の「保持 2.0 秒」（緑の保持 = 2000 − ホップ）
LED_SPAN_MS = 2000
WINDOW, DECIM, HALF = urc.WINDOW, urc.DECIM, urc.HALF


def variant_params(name: str) -> dict:
    """変種の値（detector.trial_params と同じ形。H 行には trial・hop_ms・
    trial_mean_n・trial_led_hold_ms として平らに出る）。"""
    hop_ms, mean_n = VARIANTS[name]
    return {
        "variant": name,
        "hop_ms": hop_ms,
        "mean_n": mean_n,
        "led_hold_ms": LED_SPAN_MS - hop_ms,
    }


def check_host(host: str) -> str:
    if not re.fullmatch(record.THROAT_HOST_RE, host):
        raise SystemExit(f"--host の形が違います: {host!r}")
    return host


def detector_args(variant: str, exp: dict, mode: str) -> list[str]:
    """detector.py に渡す引数。mode は live（--live --standalone）か replay
    （--replay --no-rpc）。"""
    if variant not in VARIANTS:
        raise SystemExit(f"変種は {' / '.join(VARIANTS)} のどれか: {variant!r}")
    head = (
        ["--live", "--standalone"]
        if mode == "live"
        else ["--replay", "--no-rpc"]
    )
    return head + [
        "--trial",
        variant,
        "--model",
        TRIAL_MODEL,
        "--expect-config",
        exp["m4_config"],
        "--expect-sha256",
        exp["model"]["sha256"],
    ]


def remote_command(args: list[str], seconds: int | None = None) -> str:
    """ssh で UNO Q に渡す文字列。ディレクトリは定数の TRIAL_DIR だけ。flock の
    下で起動する（記録・service と同時に動かさない。0050 決定 4）。seconds が
    あれば timeout --foreground -s TERM で上限を付ける。"""
    lim = (
        ""
        if seconds is None
        else f"timeout --foreground -s TERM {int(seconds)} "
    )
    return (
        f"cd {REMOTE_DIR} && {record.UNOQ_LOCK_PREFIX}{record.UNOQ_ENV} "
        f"{lim}python3 -u -B detector.py "
        + " ".join(shlex.quote(x) for x in args)
    )


def ssh_argv(host: str, command: str, tty: bool = False) -> list[str]:
    """record.SSH_OPTS（-T を含む）の ssh。tty なら -T の代わりに -t。"""
    opts = list(record.SSH_OPTS)
    if tty:
        opts = ["-t" if o == "-T" else o for o in opts]
    return ["ssh", *opts, host, command]


# --- live ---


def service_state(host: str) -> str | None:
    """自動起動の検出器の is-active の 1 行目（読むだけ。確かめられなければ None）。"""
    r = record._run_check(
        record.service_check_argv(host), record.UNOQ_CHECK_TIMEOUT_S
    )
    if r is None:
        return None
    return (r.stdout.splitlines() or [""])[0].strip()


def run_live(a) -> int:
    host = check_host(a.host)
    if not 0 < a.seconds <= MAX_SECONDS:
        raise SystemExit(f"--seconds は 1〜{MAX_SECONDS}: {a.seconds}")
    state = service_state(host)
    if state is None:
        print("UNO Q の自動起動の検出器の状態を確かめられませんでした。始めません")
        return 1
    if state not in record.SERVICE_STOPPED:
        print(
            f"UNO Q で自動起動の検出器（{record.UNOQ_SERVICE}）が止まっていません"
            f"（{state[:80] or '空'}）。試しと同時に動かさない。止めてから:\n"
            f"  ssh {host} 'systemctl --user stop zaitaku-detector'\n"
            "（試しの後に戻す: "
            f"ssh {host} 'systemctl --user start zaitaku-detector'）"
        )
        return 1
    exp = record.expected_unoq(CANDIDATE)
    cmd = remote_command(detector_args(a.variant, exp, "live"), a.seconds)
    tty = sys.stdin.isatty()
    p = variant_params(a.variant)
    print(
        f"試し（#64、0054。評価ではない）: {a.variant}、ホップ {p['hop_ms']} ms、"
        f"緑の保持 {p['led_hold_ms']} ms、上限 {a.seconds} 秒。止めるのは Ctrl-C",
        flush=True,
    )
    os.execvp("ssh", ssh_argv(host, cmd, tty))
    return 1  # execvp は戻らない


# --- replay ---


def main_raw_dir() -> Path:
    """main のチェックアウトの data/raw（ワークツリーの git の共通ディレクトリ
    の親。読むだけ）。"""
    try:
        r = subprocess.run(
            [
                "git",
                "-C",
                str(record.REPO_DIR),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise SystemExit("main のチェックアウトの場所を確かめられません") from None
    common = r.stdout.strip()
    if r.returncode != 0 or not common:
        raise SystemExit("main のチェックアウトの場所を確かめられません")
    return Path(common).parent / "data" / "raw"


def _regular(p: Path) -> bool:
    try:
        st = os.lstat(p)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


def check_session_path(session: Path, raw_dir: Path) -> Path:
    """中を開く前のパスの確かめ。通れば絶対パス（リンクを解かない形）を返す。
    どれかに外れれば SystemExit（開かない）。"""
    p = Path(os.path.abspath(session))
    if p.is_symlink() or p.parent.is_symlink():
        raise SystemExit(
            f"パスかその親がシンボリックリンクです（開かない）: {p.name}"
        )
    try:
        want = raw_dir.resolve(strict=True)
    except OSError:
        raise SystemExit("main のチェックアウトの data/raw/ がありません") from None
    if p.resolve().parent != want:
        raise SystemExit(
            f"main のチェックアウトの data/raw/ の直下ではありません（開かない）: {p.name}"
        )
    for n in ("meta.json", "throat.wav"):
        if not _regular(p / n):
            raise SystemExit(
                f"{n} がリンクでない普通のファイルではありません（開かない）: {p.name}"
            )
    return p


def device_windows(n_in: int, hop16: int) -> int:
    """48 kHz の n_in フレームから装置が作れる窓の数（ホップ hop16 サンプル）。
    unoq_replay_check.device_windows と同じ式で、ホップだけを変えたもの。"""
    last = n_in - 1 - HALF
    if last < 0:
        return 0
    n16 = last // DECIM + 1
    if n16 < WINDOW:
        return 0
    return (n16 - WINDOW) // hop16 + 1


def recompute(wav: np.ndarray, model: dict, variant: str) -> dict:
    """PC の再計算（unoq_replay_check.recompute と同じ道具に、ホップの格子・
    causal_mean・post_mask(hop_s=)・LedStepper(hold_ms=) を足したもの）。
    戻り値の prob は平均の前（装置の D 行と同じ）。"""
    m = urc.modules()
    pp, lr = m["postprocess"], m["led_rule"]
    p = variant_params(variant)
    hop_ms, mean_n = p["hop_ms"], p["mean_n"]
    hop16 = 16 * hop_ms
    hop_s = hop_ms / 1000
    x16 = m["throat_check"].to_analysis({"fs": 48000, "wav": wav})
    x = (x16 / 32768.0).astype(np.float32)
    n = device_windows(len(wav), hop16)
    segs = [x[hop16 * k : hop16 * k + WINDOW] for k in range(n)]
    M = (
        np.stack([m["features_v2"].mfe_one(s) for s in segs])
        if n
        else np.zeros((0, 98, 40), np.float32)
    )
    del segs
    prob = m["m4_infer"].model_prob(model, M) if n else np.zeros(0)
    cfg = model["cfg"]
    w = [hop_ms * k for k in range(n)]
    if n:
        q = pp.causal_mean(prob, mean_n)
        pos = pp.post_mask(
            q,
            np.ones(n, bool),
            hop_s * np.arange(n),
            cfg["enter"],
            cfg["exit"],
            cfg["cap_s"],
            cfg["refractory_s"],
            hop_s=hop_s,
        )
    else:
        pos = np.zeros(0, bool)
    st = lr.LedStepper(hold_ms=p["led_hold_ms"])
    led = [st.step(wi, int(pi)) for wi, pi in zip(w, pos)]
    return {
        "window_t_ms": w,
        "prob": prob,
        "positive": pos.astype(int),
        "led": np.asarray(led, int),
    }


def trial_header_error(h: dict, exp: dict, variant: str) -> str | None:
    """H 行の照合（record.header_error に、試しの trial と hop_ms を足す）。"""
    if record.header_error(h, exp, False, True, input_kind="replay"):
        return "H の値が R63 の構成・重み・手元の DEPLOY_FILES と違います"
    p = variant_params(variant)
    if (
        h.get("trial"),
        h.get("trial_mean_n"),
        h.get("trial_led_hold_ms"),
    ) != (p["variant"], p["mean_n"], p["led_hold_ms"]):
        return "H の trial が変種と違います"
    if h.get("hop_ms") != p["hop_ms"]:
        return "H の hop_ms が変種と違います"
    return None


def run_replay(a, raw_dir: Path | None = None) -> int:
    host = check_host(a.host)
    if a.variant not in VARIANTS:
        raise SystemExit(f"変種は {' / '.join(VARIANTS)} のどれか: {a.variant!r}")
    session = check_session_path(
        a.session, main_raw_dir() if raw_dir is None else raw_dir
    )
    m = urc.modules()
    urc.check_target(session, m)
    exp = record.expected_unoq(CANDIDATE)
    cmd = remote_command(detector_args(a.variant, exp, "replay"))
    t0 = time.monotonic()
    proc = subprocess.Popen(
        ssh_argv(host, cmd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    err: list = []
    errlines: list = []

    def read_stderr():
        for raw in proc.stderr:
            errlines.append(raw.decode("utf-8", "replace").rstrip())
            del errlines[:-8]

    th = threading.Thread(
        target=urc.stream_wav,
        args=(proc, session / "throat.wav", err),
        daemon=True,
    )
    th_err = threading.Thread(target=read_stderr, daemon=True)
    th.start()
    th_err.start()
    out = proc.stdout.read()  # 行はメモリに集めるだけ（書かない）
    proc.wait()
    th.join(timeout=5)
    th_err.join(timeout=5)
    elapsed = time.monotonic() - t0
    if err or proc.returncode != 0:
        print(
            f"検出器が正常に終わりませんでした（終了コード {proc.returncode}）{err}"
        )
        print("\n".join(errlines))
        return 1
    dev = urc.collect(out.decode("utf-8", "replace").splitlines())
    del out
    why = trial_header_error(dev["H"] or {}, exp, a.variant)
    if why:
        print(
            f"H 行が期待と違います: {why}（cmake --build build-unoq-trial"
            " --target deploy-unoq-trial してから）"
        )
        return 1
    wav = m["throat_check"].load_session(session)["wav"]
    model = m["m4_infer"].load_model(record.REPO_DIR / exp["model"]["path"])
    pc = recompute(wav, model, a.variant)
    del wav
    res = urc.compare(dev, pc, False)
    print(f"変種: {a.variant}（{variant_params(a.variant)}）")
    for ln in urc.format_result(res, elapsed):
        print(ln)
    return 0 if res["ok"] else 1


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live", help="UNO Q で試しを起動する（ssh の端末）")
    lv.add_argument("variant", choices=tuple(VARIANTS))
    lv.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    lv.add_argument("--host", default=record.THROAT_DEFAULT_HOST)
    rp = sub.add_parser("replay", help="学習用 meal の再生で装置と PC を照らす")
    rp.add_argument("session", type=Path)
    rp.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    rp.add_argument("--host", default=record.THROAT_DEFAULT_HOST)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.cmd == "live":
        return run_live(a)
    return run_replay(a)


if __name__ == "__main__":
    sys.exit(main())
