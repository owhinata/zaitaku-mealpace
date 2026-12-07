"""tools/trial_hop.py（Issue #64、plan #64 の 4.5・5 節 1、docs/decisions/0054）のテスト。
ssh・実機は使わない（subprocess.Popen・os.execvp・状態の確かめを差し替える）。
フォルダは一時ディレクトリに作った合成のものだけで、data/raw/ は開かない。

実行: python -B -m unittest discover -s tools
"""

from __future__ import annotations
import ast, contextlib, io, json, os, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import record
import trial_hop
import unoq_replay_check as urc

HERE = Path(__file__).resolve().parent
EXP = {
    "m4_config": "set=mfe40 classifier=cnn seeds=0,1,2 hard_negative=none post=hyst"
    " threshold=- enter=0.85 exit=0.65 cap_s=none refractory_s=0.5 arch=t4mm",
    "model": {"path": "analysis/models/m4-t4mm-4.npz", "sha256": "ab" * 32},
}


def train_name():
    fe = urc.modules()["fixed_eval"]
    names = [n for n in fe.M4_EXPECTED_TRAIN if n.endswith("_meal")]
    return names[0]


class CommandTest(unittest.TestCase):
    def test_c1_live_command_uses_trial_dir_only(self):
        for v in trial_hop.VARIANTS:
            cmd = trial_hop.remote_command(
                trial_hop.detector_args(v, EXP, "live"), 3600
            )
            self.assertTrue(cmd.startswith("cd ~/zaitaku-mealpace-trial && "))
            self.assertIn("zaitaku-mealpace-trial", cmd)
            self.assertNotIn("zaitaku-mealpace-device", cmd)
            self.assertIn(record.UNOQ_LOCK_PREFIX + record.UNOQ_ENV, cmd)
            self.assertIn("timeout --foreground -s TERM 3600 python3 -u -B detector.py", cmd)
            self.assertIn(f"--live --standalone --trial {v} --model m4-t4mm-4.npz", cmd)
            self.assertIn("--expect-sha256 " + "ab" * 32, cmd)
            self.assertNotIn("--feat", cmd)
            self.assertNotIn("--no-rpc", cmd)
            for tty in (False, True):
                argv = trial_hop.ssh_argv("arduino@unoq.local", cmd, tty)
                self.assertEqual(argv[0], "ssh")
                self.assertIn("-t" if tty else "-T", argv)
                self.assertNotIn("-T" if tty else "-t", argv)
                self.assertFalse(
                    any("zaitaku-mealpace-device" in a for a in argv)
                )
        rcmd = trial_hop.remote_command(
            trial_hop.detector_args("h100m2", EXP, "replay")
        )
        self.assertIn("--replay --no-rpc --trial h100m2 --model m4-t4mm-4.npz", rcmd)
        self.assertNotIn("timeout", rcmd)
        self.assertNotIn("zaitaku-mealpace-device", rcmd)
        self.assertTrue(rcmd.startswith("cd ~/zaitaku-mealpace-trial && "))

    def test_c2_static_no_device_dir(self):
        """trial_hop.py は R63 の配置の名前も、それを組み立てる record の関数も
        使わない。"""
        src = (HERE / "trial_hop.py").read_text(encoding="utf-8")
        self.assertNotIn("zaitaku-mealpace-device", src)
        tree = ast.parse(src)
        used = {
            n.attr
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "record"
        }
        for bad in (
            "UNOQ_DEVICE_DIR",
            "detector_command",
            "unoq_detector_argv",
            "led_off_argv",
            "detector_args",
        ):
            self.assertNotIn(bad, used)
        self.assertEqual(trial_hop.TRIAL_DIR, "zaitaku-mealpace-trial")
        # service を止める・起こすコマンドを実行しない（文として示すだけ）
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "systemctl" in node.value:
                    self.assertNotIn("--now", node.value)

    def test_c3_variants_match_detector(self):
        tree = ast.parse(
            (HERE.parent / "device" / "unoq" / "detector.py").read_text(
                encoding="utf-8"
            )
        )
        val = None
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "TRIAL_VARIANTS"
            ):
                val = ast.literal_eval(node.value)
        self.assertEqual(val, trial_hop.VARIANTS)
        self.assertEqual(
            trial_hop.variant_params("h100m3"),
            {"variant": "h100m3", "hop_ms": 100, "mean_n": 3, "led_hold_ms": 1900},
        )
        with self.assertRaises(SystemExit):
            trial_hop.detector_args("h250m3", EXP, "live")
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (
                ["live", "h100"],
                ["replay", "x", "--variant", "h100m4"],
                ["replay", "x"],
            ):
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    trial_hop.parse_args(argv)

    def test_c4_windows(self):
        for hop16 in (4000, 1600):
            for n_in in (0, 48000, 48030, 48033, 48000 * 3 + 5000, 48000 * 60):
                n16 = max(0, (n_in - 1 - 30) // 3 + 1)
                want = 0 if n16 < 16000 else (n16 - 16000) // hop16 + 1
                self.assertEqual(trial_hop.device_windows(n_in, hop16), want)
        self.assertEqual(
            trial_hop.device_windows(48000 * 60, 4000),
            urc.device_windows(48000 * 60),
        )


class LiveTest(unittest.TestCase):
    def args(self, **kw):
        a = dict(variant="h100m3", seconds=3600, host="arduino@unoq.local")
        a.update(kw)
        return SimpleNamespace(**a)

    def test_l1_service_running_prints_stop_command_and_does_not_start(self):
        for state in ("active", "activating", "", None):
            with self.subTest(state=state):
                out = io.StringIO()
                with mock.patch.object(
                    trial_hop, "service_state", return_value=state
                ), mock.patch.object(
                    trial_hop.os, "execvp", side_effect=AssertionError("起動した")
                ), contextlib.redirect_stdout(out):
                    rc = trial_hop.run_live(self.args())
                self.assertEqual(rc, 1)
                if state is not None:
                    self.assertIn("systemctl --user stop zaitaku-detector", out.getvalue())

    def test_l2_stopped_service_execs_ssh_with_trial_dir(self):
        for state in record.SERVICE_STOPPED:
            with self.subTest(state=state):
                calls = []
                with mock.patch.object(
                    trial_hop, "service_state", return_value=state
                ), mock.patch.object(
                    trial_hop.record, "expected_unoq", return_value=EXP
                ), mock.patch.object(
                    trial_hop.os, "execvp", side_effect=lambda f, a: calls.append((f, a))
                ), contextlib.redirect_stdout(io.StringIO()):
                    trial_hop.run_live(self.args(seconds=180))
                ((f, argv),) = calls
                self.assertEqual(f, "ssh")
                self.assertIn("timeout --foreground -s TERM 180 ", argv[-1])
                self.assertIn("cd ~/zaitaku-mealpace-trial && ", argv[-1])
                self.assertNotIn("zaitaku-mealpace-device", " ".join(argv))

    def test_l3_service_check_reads_only(self):
        argv = record.service_check_argv("arduino@unoq.local")
        self.assertIn("systemctl --user is-active zaitaku-detector.service", argv[-1])
        for bad in ("-o", "a b", "x;y"):
            with self.subTest(host=bad), self.assertRaises(SystemExit):
                trial_hop.check_host(bad)
        with self.assertRaises(SystemExit):
            trial_hop.run_live(self.args(seconds=0))


class SessionPathTest(unittest.TestCase):
    """中を開く前の確かめ。meta.json は壊れた JSON にしておき、開けば
    JSONDecodeError になる（SystemExit の文で、開く前に止まったことを見る）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.raw = self.t / "raw"
        self.raw.mkdir()
        self.name = train_name()

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, parent: Path, name: str, meta="{", fw=None):
        d = parent / name
        d.mkdir(parents=True)
        (d / "meta.json").write_text(
            meta if fw is None else json.dumps({"fw": fw}), encoding="utf-8"
        )
        (d / "throat.wav").write_bytes(b"")  # 合成（中身なし）
        return d

    def refuse(self, path, raw=None, text=None):
        with self.assertRaises(SystemExit) as cm:
            p = trial_hop.check_session_path(path, raw or self.raw)
            urc.check_target(p, urc.modules())
        if text:
            self.assertIn(text, str(cm.exception))
        return str(cm.exception)

    def test_p1_name_not_in_train_stops_before_open(self):
        d = self.make(self.raw, "20991231-000000_self_meal")
        self.refuse(d, text="M4-TRAIN に無い名前")
        d2 = self.make(self.raw, self.name.replace("_meal", "_water"))
        self.refuse(d2)

    def test_p2_train_name_outside_raw_dir(self):
        d = self.make(self.t / "elsewhere", self.name)
        self.refuse(d, text="data/raw/ の直下ではありません")
        # 深い所（raw の下の下）も止まる
        d2 = self.make(self.raw / "sub", self.name)
        self.refuse(d2, text="data/raw/ の直下ではありません")

    def test_p3_symlink_session_or_parent(self):
        real = self.make(self.t / "elsewhere", self.name)
        link = self.raw / self.name
        link.symlink_to(real, target_is_directory=True)
        self.refuse(link, text="シンボリックリンク")
        link.unlink()
        # 親がリンク（raw を指す）
        real2 = self.make(self.raw, self.name)
        rawlink = self.t / "rawlink"
        rawlink.symlink_to(self.raw, target_is_directory=True)
        self.refuse(rawlink / real2.name, raw=self.raw, text="シンボリックリンク")
        # raw_dir 自身がリンクでも、親の resolve が同じで、パスにリンクが無ければ通る
        p = trial_hop.check_session_path(real2, rawlink)
        self.assertEqual(p, real2)

    def test_p4_meta_or_wav_not_regular(self):
        d = self.make(self.raw, self.name)
        other = self.t / "meta-real.json"
        other.write_text("{", encoding="utf-8")
        (d / "meta.json").unlink()
        (d / "meta.json").symlink_to(other)
        self.refuse(d, text="meta.json がリンクでない普通のファイルではありません")
        (d / "meta.json").unlink()
        (d / "meta.json").write_text("{", encoding="utf-8")
        (d / "throat.wav").unlink()
        (d / "throat.wav").mkdir()
        self.refuse(d, text="throat.wav がリンクでない普通のファイルではありません")
        (d / "throat.wav").rmdir()
        self.refuse(d, text="throat.wav")

    def test_p5_valid_synthetic_session_passes(self):
        d = self.make(self.raw, self.name, fw="pc-throat")
        p = trial_hop.check_session_path(d, self.raw)
        urc.check_target(p, urc.modules())  # 止まらない
        # 相対パスでも同じ
        cwd = os.getcwd()
        try:
            os.chdir(self.raw)
            self.assertEqual(
                trial_hop.check_session_path(Path(self.name), self.raw), d
            )
        finally:
            os.chdir(cwd)

    def test_p6_run_replay_refuses_before_ssh(self):
        d = self.make(self.t / "elsewhere", self.name)
        a = SimpleNamespace(session=d, variant="h100m3", host="arduino@unoq.local")
        with mock.patch.object(
            trial_hop.subprocess, "Popen", side_effect=AssertionError("ssh を起こした")
        ), self.assertRaises(SystemExit):
            trial_hop.run_replay(a, raw_dir=self.raw)

    def test_p7_main_raw_dir_is_main_checkout(self):
        raw = trial_hop.main_raw_dir()  # git の共通ディレクトリの親（読むだけ）
        self.assertEqual(raw.name, "raw")
        self.assertEqual(raw.parent.name, "data")
        self.assertTrue((raw.parent.parent / ".git").exists())


FAKE_SSH = r"""#!/bin/sh
# 偽の ssh: 呼ばれた引数を記録し、最後の引数（UNO Q で走るコマンド）を
# FAKE_HOME をホームにしてこの PC の sh で走らせる。FAKE_SSH_FAIL なら 255
echo "ssh $*" >> "$FAKE_LOG"
if [ -n "$FAKE_SSH_FAIL" ]; then exit 255; fi
for last; do :; done
HOME="$FAKE_HOME" exec sh -c "$last"
"""
FAKE_RSYNC = r"""#!/bin/sh
# 偽の rsync: 引数と、標準入力の一覧の行数を記録するだけ（送らない）
n=$(wc -l)
echo "rsync $* lines=$n" >> "$FAKE_LOG"
"""


class CMakeTrialTargetTest(unittest.TestCase):
    """deploy-unoq-trial: 検査 → UNO Q の上の確かめ（偽の ssh）→ rsync（偽）の順。
    deploy-unoq は取り込みの後（0055）、守りなしで検査 → rsync（ssh なし。宛先は
    ~/zaitaku-mealpace-device/）。ビルドのディレクトリは一時ディレクトリ。
    実機・本物の ssh・rsync は使わない。"""

    @classmethod
    def setUpClass(cls):
        import shutil, subprocess

        cls.sp = subprocess
        cmake = shutil.which("cmake")
        if cmake is None:
            raise unittest.SkipTest("cmake が無い")
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.log = t / "log"
        cls.home = t / "home"
        for name, body in (("ssh", FAKE_SSH), ("rsync", FAKE_RSYNC)):
            p = t / f"fake-{name}"
            p.write_text(body, encoding="utf-8")
            p.chmod(0o755)
        cls.build = t / "build"
        r = subprocess.run(
            [
                cmake,
                "-S",
                str(HERE.parent),
                "-B",
                str(cls.build),
                "-DSKETCH_NAME=unoq_mcu",
                f"-DARDUINO_CLI={shutil.which('true')}",
                f"-DSSH={t / 'fake-ssh'}",
                f"-DRSYNC={t / 'fake-rsync'}",
                "-DUNOQ_HOST=fakehost",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode != 0:
            cls.tmp.cleanup()
            raise AssertionError(f"cmake の configure が失敗: {r.stderr[-1000:]}")
        cls.cmake = cmake

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        import shutil

        if self.home.exists():
            shutil.rmtree(self.home)
        self.home.mkdir()
        if self.log.exists():
            self.log.unlink()

    def run_target(self, target, fail_ssh=False):
        env = dict(os.environ)
        env.update(FAKE_LOG=str(self.log), FAKE_HOME=str(self.home))
        env.pop("FAKE_SSH_FAIL", None)
        if fail_ssh:
            env["FAKE_SSH_FAIL"] = "1"
        r = self.sp.run(
            [self.cmake, "--build", str(self.build), "--target", target],
            stdin=self.sp.DEVNULL,  # 偽の rsync が標準入力を数える（端末を待たない）
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        log = (
            self.log.read_text(encoding="utf-8").splitlines()
            if self.log.exists()
            else []
        )
        return r.returncode, log, r.stdout + r.stderr

    def assertStopped(self, rc, log, out, text):
        self.assertNotEqual(rc, 0)
        self.assertEqual([ln.split()[0] for ln in log], ["ssh"])
        if text:
            self.assertIn(text, out)

    def test_k1_order_checks_then_remote_then_rsync(self):
        rc, log, out = self.run_target("deploy-unoq-trial")
        self.assertEqual(rc, 0, out[-2000:])
        self.assertEqual([ln.split()[0] for ln in log], ["ssh", "rsync"])
        ssh = log[0]
        self.assertIn("-o BatchMode=yes", ssh)
        self.assertIn(" fakehost ", ssh)
        self.assertIn("t=zaitaku-mealpace-trial; d=zaitaku-mealpace-device;", ssh)
        self.assertTrue(
            log[1].endswith("fakehost:zaitaku-mealpace-trial/ lines=15"), log[1]
        )
        self.assertIn("--files-from=-", log[1])
        # 生成された命令の順: 一覧の検査 2 つ → ssh → rsync
        mk = (
            self.build / "CMakeFiles" / "deploy-unoq-trial.dir" / "build.make"
        ).read_text(encoding="utf-8")
        i_grep = mk.index("DEPLOY_FILES に配れない行がある")
        i_real = mk.index("device/unoq/ の普通のファイルではない")
        i_ssh = mk.index("fake-ssh")
        i_rsync = mk.index("fake-rsync")
        self.assertLess(i_grep, i_real)
        self.assertLess(i_real, i_ssh)
        self.assertLess(i_ssh, i_rsync)
        # 別々の実体のディレクトリが両方あっても通る
        (self.home / "zaitaku-mealpace-trial").mkdir()
        (self.home / "zaitaku-mealpace-device").mkdir()
        self.log.unlink()
        rc, log, out = self.run_target("deploy-unoq-trial")
        self.assertEqual(rc, 0, out[-2000:])
        self.assertEqual([ln.split()[0] for ln in log], ["ssh", "rsync"])

    def test_k2_trial_is_symlink(self):
        (self.home / "elsewhere").mkdir()
        (self.home / "zaitaku-mealpace-trial").symlink_to(self.home / "elsewhere")
        self.assertStopped(
            *self.run_target("deploy-unoq-trial"), "シンボリックリンク（配らない）"
        )

    def test_k3_trial_is_not_directory(self):
        (self.home / "zaitaku-mealpace-trial").write_text("x", encoding="utf-8")
        self.assertStopped(
            *self.run_target("deploy-unoq-trial"), "ディレクトリではない（配らない）"
        )

    def test_k4_same_place_as_device_dir(self):
        (self.home / "zaitaku-mealpace-trial").mkdir()
        (self.home / "zaitaku-mealpace-device").symlink_to(
            self.home / "zaitaku-mealpace-trial"
        )
        self.assertStopped(
            *self.run_target("deploy-unoq-trial"),
            "実体が ~/zaitaku-mealpace-device と同じ",
        )

    def test_k5_ssh_failure_stops(self):
        self.assertStopped(
            *self.run_target("deploy-unoq-trial", fail_ssh=True), None
        )

    def test_k6_deploy_unoq_runs_checks_then_rsync_to_device_dir(self):
        # 取り込みの後（0055）は試しの守りが無く、7009f19 と同じ形: 一覧の検査 2 つ →
        # rsync（--files-from は DEPLOY_FILES、宛先は ~/zaitaku-mealpace-device/）。ssh は呼ばない
        rc, log, out = self.run_target("deploy-unoq")
        self.assertEqual(rc, 0, out[-2000:])
        self.assertEqual([ln.split()[0] for ln in log], ["rsync"])
        self.assertIn("--files-from=", log[0])
        self.assertIn("DEPLOY_FILES", log[0])
        self.assertTrue(
            log[0].endswith("fakehost:zaitaku-mealpace-device/ lines=0"), log[0]
        )
        self.assertNotIn("deploy-unoq-trial を使う", out)
        mk = (
            self.build / "CMakeFiles" / "deploy-unoq.dir" / "build.make"
        ).read_text(encoding="utf-8")
        self.assertNotIn("trial/hop-100ms", mk)
        i_grep = mk.index("DEPLOY_FILES に配れない行がある")
        i_real = mk.index("device/unoq/ の普通のファイルではない")
        i_rsync = mk.index("fake-rsync")
        self.assertLess(i_grep, i_real)
        self.assertLess(i_real, i_rsync)


class HeaderTest(unittest.TestCase):
    def test_h1_trial_keys(self):
        exp = dict(EXP, code_sha256="cd" * 32)
        h = {
            "fw": record.UNOQ_FW,
            "m4_config": EXP["m4_config"],
            "model_sha256": EXP["model"]["sha256"],
            "code_sha256": "cd" * 32,
            "input": "replay",
            "rpc": False,
            "hop_ms": 100,
            "trial": "h100m3",
            "trial_mean_n": 3,
            "trial_led_hold_ms": 1900,
        }
        self.assertIsNone(trial_hop.trial_header_error(h, exp, "h100m3"))
        self.assertIsNotNone(trial_hop.trial_header_error(h, exp, "h100m2"))
        self.assertIsNotNone(
            trial_hop.trial_header_error(dict(h, hop_ms=250), exp, "h100m3")
        )
        self.assertIsNotNone(
            trial_hop.trial_header_error(dict(h, code_sha256="0"), exp, "h100m3")
        )
        msg = trial_hop.trial_header_error(dict(h, code_sha256="0"), exp, "h100m3")
        self.assertNotIn("zaitaku-mealpace-device", msg)
        # 平らな H 行は record.parse_detector_line で読める
        line = "H " + json.dumps(h, ensure_ascii=False)
        self.assertEqual(record.parse_detector_line(line), ("H", h))


if __name__ == "__main__":
    unittest.main()
