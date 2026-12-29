"""Host-only regression tests for the transient launcher."""
import contextlib
import importlib.util
import io
import json
import os
import shlex
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

spec = importlib.util.spec_from_file_location("spark_native", Path(__file__).with_name("spark-native.py"))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class NativeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.status = self.root / "status.json"
        self.start_patch(patch.object(launcher, "SOCK", self.root / "attic.sock"))
        self.start_patch(patch.object(launcher, "PLAN", self.root / "launch.json"))

    def start_patch(self, obj):
        self.addCleanup(obj.stop)
        return obj.start()

    def write_status(self, **values):
        doc = dict(state="ready", validated=True, updated=int(time.time()), every_s=10,
                   size_mib=512, free_mib=512, largest_mib=512)
        doc.update(values)
        self.status.write_text(json.dumps(doc))

    def test_loan(self):
        for largest, expected in ((512, "512"), (510, "510"), (257, "256")):
            self.write_status(largest_mib=largest)
            self.assertEqual(launcher.attic_mib(), expected)

    def test_unavailable_loan(self):
        for change in ({"largest_mib": 0}, {"free_mib": 510}, {"validated": False},
                       {"state": "probing"}, {"updated": 1}, {"largest_mib": "512"}):
            self.write_status(**change)
            with self.assertRaises(SystemExit):
                launcher.attic_mib()

    def test_capture(self):
        paths = ("/model", "/engram", "/assets", "/prepared",
                 "/run/secrets/rank-secret", "/run/secrets/tensorfold-api-key")
        info = {
            "Config": {
                "Cmd": ["tensorfold-dsv41", "serve", "/model", "--host", "0.0.0.0",
                        "--api-key-file", paths[-1]],
                "Env": ["TF_TP_WORLD=2", "TF_COMM_BACKEND=roce", "TF_TP_RANK=0",
                        "TF_RANK_SECRET_FILE=" + paths[-2], "TF_CUDA_CARVEOUT_KEY=omit",
                        "TF_DSV41_VISION_ADDR=old", "API_KEY=omit"],
            },
            "Mounts": [dict(Destination=d, Source="/local" + d, Type="bind") for d in paths],
            "State": {"Running": True},
        }
        cmd, env = launcher.capture(info)
        self.assertEqual(cmd[2:], ["/local/model", "--host", "127.0.0.1",
                                   "--api-key-file", "/local" + paths[-1]])
        self.assertEqual(env["TF_RANK_SECRET_FILE"], "/local" + paths[-2])
        for key in ("TF_CUDA_CARVEOUT_KEY", "TF_DSV41_VISION_ADDR", "API_KEY"):
            self.assertNotIn(key, env)

    def test_vision_weight_residency(self):
        self.start_patch(patch.object(launcher, "ENCODER", Path(__file__)))
        self.start_patch(patch.object(launcher, "VISION_PY", Path(sys.executable)))
        (self.root / "model.safetensors.index.json").touch()
        cmd = ["rank", "serve", str(self.root)]
        env = {"TF_RANK_SECRET_FILE": "/private/rank-secret"}
        for options, enabled, idle in (({}, "0", "60"), ({"preload": True}, "1", "0")):
            with self.subTest(options=options):
                args = launcher.vision_unit(cmd, env, 1000, **options)
                self.assertIn("--setenv=VISION_PRELOAD=" + enabled, args)
                self.assertEqual(args[args.index("--idle-unload-s") + 1], idle)
                self.assertEqual(args[args.index("--cache-mib") + 1], "0")

    def test_pool_override(self):
        # Exercise both halves of systemd-run with no real service or GPU.
        self.start_patch(patch.object(os, "isatty", return_value=True))
        env = dict(TF_TP_RANK="1", TF_TP_WORLD="2", TF_COMM_BACKEND="roce",
                   TF_TP_MASTER="peer", TF_TP_PORT="29571",
                   TF_TP_ROCE_HCA="test", TF_DSV41_CONTEXT="1048576",
                   TF_DSV41_POOL_TOKENS="1572864", TF_CUDA_CARVEOUT="1",
                   TF_CUDA_CARVEOUT_SOURCE="daemon", TF_CUDA_CARVEOUT_MIB="510")
        plan = json.dumps([["example", "follow", "/local/model"], env])
        launcher.PLAN.write_text(plan)
        self.start_patch(patch.dict(sys.modules, {"pwd": unittest.mock.Mock()}))
        sys.modules["pwd"].getpwuid.return_value.pw_dir = str(self.root)
        self.start_patch(patch.object(Path, "home", return_value=self.root))
        self.start_patch(patch.object(launcher.socket, "gethostname", return_value="spark-worker"))
        self.start_patch(patch.dict(os.environ, INVOCATION_ID="test", CREDENTIALS_DIRECTORY=str(self.root)))
        for name, result in (("getuid", 1000), ("umask", 0), ("access", True),
                             ("pidfd_open", 45), ("close", None)):
            self.start_patch(patch.object(os, name, return_value=result, create=True))
        self.start_patch(patch.object(launcher, "check"))
        self.start_patch(patch.object(launcher, "unit_options", return_value=[]))
        self.start_patch(patch.object(launcher, "available", return_value=120 << 20))
        self.start_patch(patch.object(launcher.sp, "Popen"))
        run = self.start_patch(patch.object(launcher.sp, "run"))
        execute = self.start_patch(patch.object(os, "execve"))
        self.write_status(largest_mib=510)
        with self.assertRaises(SystemExit):
            launcher.cli(["start", "--pool-tokens", "1499392"])
        run.assert_not_called()
        for extra, expected in [(["--pool-tokens", "1499136"], "1499136"), ([], "1572864")]:
            launcher.cli(["start", *extra])
            argv = run.call_args.args[0]
            self.write_status(largest_mib=512)
            launcher.cli(argv[argv.index(launcher.SCRIPT) + 1:])
            result = execute.call_args.args[2]
            self.assertEqual(result["TF_DSV41_POOL_TOKENS"], expected)
            self.assertEqual(result["TF_DSV41_CONTEXT"], "1048576")
            self.assertEqual(result["TF_CUDA_CARVEOUT_MIB"], "512")
            self.assertEqual(launcher.PLAN.read_text(), plan)


class GroupTest(unittest.TestCase):
    """Run the actual coordinator and remote CLI in one process with fake SSH and units."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.me = 0
        self.names = ["spark-head"] + [f"worker-{i}" for i in range(1, 8)]
        self.peers = [f"login@192.0.2.{i}" for i in range(1, 8)]
        self.hosts = {name: (str(i), "tf-dsv41", "follow") for i, name in enumerate(self.names)}
        self.hosts[self.names[0]] = ("0", "tensorfold-dsv41", "serve")
        self.mock(launcher, "HOSTS", self.hosts)
        self.tty = self.mock(os, "isatty", return_value=True)
        self.mock(launcher.socket, "gethostname", side_effect=lambda: self.names[self.me])
        self.mock(Path, "home", return_value=self.root)
        pwd = unittest.mock.Mock()
        pwd.getpwuid.return_value.pw_dir = str(self.root)
        self.enterContext(patch.dict(sys.modules, {"pwd": pwd}))
        self.mock(os, "getuid", return_value=1000, create=True)
        self.mock(os, "umask")
        self.mock(launcher, "PLAN", self.root / "0.json")
        self.mock(launcher, "check")
        self.mock(launcher, "unit_options", side_effect=lambda *_: [])
        self.mock(launcher, "available", return_value=120 << 20)
        self.mock(launcher, "vision_unit", return_value=["mock-vision"])
        self.logs = self.mock(launcher, "startup_logs")
        self.mock(launcher.sp, "run", side_effect=self.run_command)
        self.mock(launcher.sp, "check_output", side_effect=self.show)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.calls, self.units, self.stopped, self.flushed = [], {}, [], []
        self.mock(launcher, "memory_snapshot", return_value={"MemFree": 1024})
        self.fail_flush = None
        self.fail = None
        self.plans(2)

    def mock(self, owner, name, *args, **kw):
        return self.enterContext(patch.object(owner, name, *args, **kw))

    def plans(self, world):
        for rank in range(world):
            env = dict(TF_TP_WORLD=str(world), TF_TP_RANK=str(rank), TF_COMM_BACKEND="roce",
                       TF_TP_MASTER="192.0.2.200", TF_TP_PORT="29571", TF_DSV41_POOL_TOKENS="1572864",
                       TF_RANK_SECRET_FILE="/private/do-not-send", TF_TP_ROCE_HCA=f"nic-{rank}")
            (self.root / f"{rank}.json").write_text(json.dumps([["rank"], env]))

    def show(self, argv, **kw):
        if argv[4] == "ActiveState":
            return "active" if self.me in self.units else "inactive"
        self.assertEqual(argv[4], "Description")
        return self.units.get(self.me, "")

    def run_command(self, argv, **kw):
        self.assertTrue(kw["check"])
        self.calls.append((self.me, argv))
        if argv[0] == "ssh":
            self.assertEqual(self.me, 0)
            self.assertEqual(argv[-3], "--")
            parts = shlex.split(argv[-1])
            self.assertEqual(parts[:4], ["exec", "python3", "-I", "$HOME/spark-native.py"])
            self.assertNotIn("do-not-send", argv[-1])
            self.assertNotIn("--vision", parts)
            self.assertNotIn("--preload-vision", parts)
            self.assertIn("-T" if "--check" in parts else "-t", argv)
            self.me = 1 + self.peers.index(argv[-2])
            try:
                with patch.object(launcher, "PLAN", self.root / f"{self.me}.json"):
                    launcher.cli(parts[4:])
            finally:
                self.me = 0
        elif argv[:2] == ["sudo", "systemd-run"]:
            if self.fail == self.me:
                self.units[self.me] = "unrelated"
                raise launcher.sp.CalledProcessError(1, argv)
            self.units[self.me] = next(v.split("=", 1)[1] for v in argv if v.startswith("--description="))
        elif argv == ["sudo", "-n", "systemctl", "stop", "tf-native.service"]:
            self.stopped.append(self.me)
            del self.units[self.me]
        elif argv == ["sudo", "-n", "sysctl", "-w", "vm.drop_caches=2"]:
            self.assertNotIn(self.me, self.units)
            self.flushed.append(self.me)
            if self.me == self.fail_flush:
                raise launcher.sp.CalledProcessError(1, argv)
        elif argv[0] == "mock-vision":
            self.assertEqual(self.me, 0)
        else:
            self.assertEqual(argv, ["sudo", "-v"])

    def test_peer_lists(self):
        for targets in ([], self.peers + ["extra"], ["-v"], ["user@-p"], ["user@@name"],
                        ["a;b"], ["a b"], ["bad\nname"], ["user@host", "HOST"],
                        ["2001:db8::1", "2001:0db8::1"], ["192.0.2.999"]):
            with self.subTest(targets=targets), self.assertRaises(SystemExit):
                launcher.peer_list(targets, None)
        self.assertEqual(launcher.peer_list(["worker", "user@2001:db8::2"], None),
                         ("worker", "user@2001:db8::2"))
        for args in (["logs", "--peers", "w"], ["start", "--config", "a", "--peers", "b"],
                     ["start", "--no-flush"], ["stop", "--vision"], ["stop", "--pool-tokens", "512"],
                     ["stop", "--preload-vision"], ["vision-setup", "--preload-vision"],
                     ["start", "--check", "--expect", "{}", "--preload-vision"],
                     ["capture", "--check"], ["start", "--launch-id", "x"]):
            with self.assertRaises(SystemExit):
                launcher.cli(args)
        self.assertEqual(self.calls, [])

    def test_detached_stock_launcher_never_attempts_authentication(self):
        self.tty.return_value = False
        tag = "spark-native-" + "a" * 32
        batch = ["--peers", self.peers[0], "--launch-id", tag]
        self.units = {0: tag, 1: tag}
        for args in (["start", *batch, "--vision", "--pool-tokens", "1499136"],
                     ["start", *batch, "--preload-vision"],
                     ["stop", *batch, "--no-flush"], ["start"], ["stop"],
                     ["_cancel", "--launch-id", tag], ["logs"], ["capture"], ["vision-setup"]):
            with self.subTest(action=args[0]), self.assertRaisesRegex(SystemExit, "terminal"):
                launcher.cli(args)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.units, {0: tag, 1: tag})

    def test_detached_read_only_checks(self):
        self.tty.return_value = False
        for action in ("start", "stop"):
            launcher.cli([action, "--peers", self.peers[0], "--check"])
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all(cmd[0] == "ssh" and "--check" in cmd[-1] for _, cmd in self.calls))

    def test_config_preflight_only(self):
        config = self.root / "peers.conf"
        config.write_text("# SSH destinations\n\n  " + self.peers[0] + "  # rank one\n")
        launcher.cli(["start", "--check", "--config", str(config), "--vision"])
        self.assertEqual(len(self.calls), 1)
        self.assertIn("--check", self.calls[0][1][-1])
        self.assertEqual(self.units, {})
        self.logs.assert_not_called()
        config.write_text(" # no workers\n")
        with self.assertRaises(SystemExit):
            launcher.cli(["start", "--config", str(config)])

    def test_start_pair(self):
        before = launcher.PLAN.read_bytes()
        launcher.cli(["start", "--peers", self.peers[0], "--vision", "--pool-tokens", "1499136"])
        self.assertFalse(launcher.vision_unit.call_args.kwargs.get("preload", False))
        starts = [(rank, args) for rank, args in self.calls if "systemd-run" in args]
        self.assertEqual([rank for rank, _ in starts], [1, 0])
        self.assertEqual(self.units[0], self.units[1])
        for rank, args in starts:
            self.assertEqual(args[args.index("--pool-tokens") + 1], "1499136")
            self.assertEqual(any("TF_DSV41_VISION_ADDR=" in s for s in args), rank == 0)
            expected = json.loads(args[args.index("--expect") + 1])
            self.assertEqual(expected["TF_TP_RANK"], str(rank))
            self.assertEqual(expected["TF_DSV41_POOL_TOKENS"], "1499136")
        self.assertEqual(self.calls[-1], (0, ["mock-vision", "--description=" + self.units[0]]))
        self.logs.assert_called_once_with(["rank"], False, True)
        self.assertEqual(launcher.PLAN.read_bytes(), before)

    def test_preload_implies_head_vision(self):
        tag = "spark-native-" + "a" * 32
        launcher.cli(["start", "--peers", self.peers[0], "--preload-vision", "--launch-id", tag])
        self.assertEqual(self.units, {0: tag, 1: tag})
        launcher.vision_unit.assert_called_once()
        self.assertTrue(launcher.vision_unit.call_args.kwargs["preload"])
        for rank, args in self.calls:
            if "systemd-run" in args:
                self.assertEqual(any("TF_DSV41_VISION_ADDR=" in arg for arg in args), rank == 0)
        self.assertEqual(self.calls[-1], (0, ["mock-vision", "--description=" + tag]))
        self.logs.assert_called_once_with(["rank"], False, True)

    def test_preload_check_and_worker_rejection(self):
        launcher.cli(["start", "--vision", "--preload-vision", "--check"])
        self.assertTrue(launcher.vision_unit.call_args.kwargs["preload"])
        self.me = 1
        with self.assertRaisesRegex(SystemExit, "rank 0"):
            launcher.cli(["start", "--preload-vision"])
        self.assertEqual(self.calls, [])

    def test_old_helper_rejected_before_worker_dispatch(self):
        self.tty.return_value = False
        control = ["sudo", "-kn", "test-control"]
        self.mock(launcher, "CONTROL", control, create=True)
        for flags in ([], ["--check"]):
            with self.subTest(flags=flags), patch.object(
                    launcher.sp, "run", side_effect=launcher.sp.CalledProcessError(1, control)) as run:
                with self.assertRaises(launcher.sp.CalledProcessError):
                    launcher.cli(["start", "--preload-vision", "--peers", self.peers[0], *flags])
                run.assert_called_once_with([*control, "check", "preload"], check=True)
        self.assertFalse(self.units)

    def test_world_and_rank_order(self):
        with self.assertRaisesRegex(SystemExit, "TP2"):
            launcher.cli(["start", "--peers", *self.peers])
        self.assertFalse(self.calls)
        self.plans(8)
        with self.assertRaisesRegex(SystemExit, "multiple of 2048"):
            launcher.cli(["start", "--peers", *self.peers, "--pool-tokens", "512"])
        with self.assertRaisesRegex(SystemExit, "TF_TP_RANK"):
            launcher.cli(["start", "--peers", *reversed(self.peers)])
        self.assertFalse(self.units)
        launcher.cli(["start", "--peers", *self.peers])
        self.assertEqual(list(self.units), [1, 2, 3, 4, 5, 6, 7, 0])

    def test_reject_mismatched_or_busy_peer_before_dispatch(self):
        self.plans(4)
        path = self.root / "3.json"
        saved = path.read_text()
        for field in ("TF_TP_WORLD", "TF_TP_PORT", "TF_TP_MASTER", "TF_DSV41_POOL_TOKENS"):
            cmd, env = json.loads(saved)
            env[field] = "2"
            path.write_text(json.dumps([cmd, env]))
            with self.assertRaisesRegex(SystemExit, field):
                launcher.cli(["start", "--peers", *self.peers[:3]])
        path.write_text(saved)
        self.units[3] = "old"
        with self.assertRaisesRegex(SystemExit, "not stopped"):
            launcher.cli(["start", "--peers", *self.peers[:3]])
        self.assertTrue(all(argv[0] == "ssh" and "--check" in argv[-1] for _, argv in self.calls))

    def test_rollback_only_this_launch(self):
        self.plans(4)
        self.fail = 3
        with self.assertRaisesRegex(SystemExit, "Command failed on"):
            launcher.cli(["start", "--peers", *self.peers[:3]])
        self.assertEqual(self.stopped, [2, 1])
        self.assertEqual(self.units, {3: "unrelated"})
        self.logs.assert_not_called()

    def test_head_failure_and_detach(self):
        self.fail = 0
        with self.assertRaises(launcher.sp.CalledProcessError):
            launcher.cli(["start", "--peers", self.peers[0]])
        self.assertEqual(self.stopped, [1])
        self.units.clear()
        self.fail = None
        self.logs.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            launcher.cli(["start", "--peers", self.peers[0]])
        self.assertEqual(list(self.units), [1, 0])

    def test_changed_plan_rejected_inside_service(self):
        launcher.cli(["start", "--peers", self.peers[0]])
        argv = next(args for rank, args in self.calls if rank == 0 and "systemd-run" in args)
        cmd, env = json.loads(launcher.PLAN.read_text())
        env["TF_TP_PORT"] = "29572"
        launcher.PLAN.write_text(json.dumps([cmd, env]))
        with self.assertRaisesRegex(SystemExit, "TF_TP_PORT"):
            launcher.cli(argv[argv.index(launcher.SCRIPT) + 1:])

    def test_managed_start_stop_without_flush(self):
        tag = "spark-native-" + "a" * 32
        group = ["--peers", self.peers[0], "--launch-id", tag]
        launcher.cli(["start", *group, "--vision", "--pool-tokens", "1499136"])
        self.assertEqual(self.units, {0: tag, 1: tag})
        self.logs.assert_called_once()
        launcher.cli(["stop", *group, "--check", "--no-flush"])
        self.assertFalse(self.stopped)
        self.assertFalse(self.flushed)
        with patch.object(launcher, "wait_for_loan") as wait:
            launcher.cli(["stop", *group, "--no-flush"])
            self.assertEqual(wait.call_count, 2)
        self.assertEqual(self.stopped, [0, 1])
        self.assertFalse(self.flushed)
        launcher.memory_snapshot.assert_not_called()

    def test_stop_after_peer_exit_still_flushes_both(self):
        self.units[0] = "old"
        config = self.root / "workers.conf"
        config.write_text(self.peers[0] + "  # worker\n")
        launcher.cli(["stop", "--config", str(config)])
        self.assertEqual(self.stopped, [0])
        self.assertEqual(self.flushed, [0, 1])
        self.assertEqual(launcher.memory_snapshot.call_count, 4)

    def test_stop_checks_every_peer_before_changes(self):
        self.plans(4)
        self.units = {i: "old" for i in range(4)}
        for targets in ([self.peers[0]], [self.peers[i] for i in (0, 2, 1)]):
            with self.assertRaises(SystemExit):
                launcher.cli(["stop", "--peers", *targets])
        file = self.root / "3.json"
        cmd, env = json.loads(file.read_text())
        env["TF_TP_MASTER"] = "other"
        file.write_text(json.dumps([cmd, env]))
        with self.assertRaisesRegex(SystemExit, "rendezvous"):
            launcher.cli(["stop", "--peers", *self.peers[:3]])
        self.assertFalse(self.stopped)
        self.assertFalse(self.flushed)
        self.assertTrue(all(cmd[0] == "ssh" and "--check" in cmd[-1] for _, cmd in self.calls))

    def test_stop_visits_remaining_hosts_after_failure(self):
        self.plans(4)
        self.units = {i: "old" for i in range(4)}
        self.fail_flush = 2
        with self.assertRaisesRegex(SystemExit, "Incomplete shutdown"):
            launcher.cli(["stop", "--peers", *self.peers[:3]])
        self.assertEqual(self.stopped, [0, 1, 2, 3])
        self.assertEqual(self.flushed, self.stopped)

    def test_managed_stop_refuses_replacement(self):
        tag = "spark-native-" + "b" * 32
        self.units = {0: tag, 1: "someone-else"}
        with self.assertRaisesRegex(SystemExit, "different launch"):
            launcher.cli(["stop", "--peers", self.peers[0], "--launch-id", tag])
        self.assertFalse(self.stopped)
        self.assertFalse(self.flushed)

    def test_benchmark_readiness_failure_rolls_back_without_flush(self):
        self.logs.side_effect = SystemExit("no API")
        with self.assertRaisesRegex(SystemExit, "no API"):
            launcher.cli(["start", "--peers", self.peers[0], "--launch-id", "spark-native-" + "1" * 32])
        self.assertEqual(self.stopped, [0, 1])
        self.assertFalse(self.flushed)

    def test_stop_missing_plans_and_seven_workers(self):
        self.plans(8)
        launcher.PLAN.unlink()
        (self.root / "7.json").unlink()
        self.mock(launcher, "SOCK", self.root / "attic.sock")
        self.units = {i: "old" for i in range(8)}
        launcher.cli(["stop", "--peers", *self.peers, "--no-flush"])
        self.assertEqual(self.stopped, list(range(8)))
        self.assertFalse(self.flushed)

    def test_update_preserves_each_mapping_and_backup(self):
        path = Path(__file__).with_name("update-launcher.py")
        spec = importlib.util.spec_from_file_location("update", path)
        update = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(update)
        source = Path(launcher.SCRIPT).read_bytes()
        for i in (0, 1):
            home = self.root / str(i)
            home.mkdir()
            script = home / "spark-native.py"
            mapping = f'HOSTS = {{"local-{i}": ("{i}", "test", "test")}}'.encode()
            old = b"# previous\n" + mapping + b"\n"
            script.write_bytes(old)
            for _ in range(2):
                with patch.object(Path, "home", return_value=home), patch.object(
                        sys, "stdin", io.TextIOWrapper(io.BytesIO(source))):
                    exec(update.INSTALL, {})
            self.assertIn(mapping, script.read_bytes())
            self.assertIn(b'"--peers"', script.read_bytes())
            backup, = home.glob("*.previous")
            self.assertEqual(backup.read_bytes(), old)
            private = old + b"CONTROL = ['/usr/bin/sudo', '-kn', '/usr/local/sbin/spark-native-ctl']\n"
            script.write_bytes(private)
            with patch.object(Path, "home", return_value=home), patch.object(
                    sys, "stdin", io.TextIOWrapper(io.BytesIO(source))):
                exec(update.INSTALL, {})
            self.assertEqual(script.read_bytes(), private)
            self.assertEqual(list(home.glob("*.previous")), [backup])
            before = home / "spark-native.py.before-sudo"
            before.write_bytes(old)
            script.write_bytes(old)
            with patch.object(Path, "home", return_value=home), patch.object(
                    sys, "stdin", io.TextIOWrapper(io.BytesIO(source))), self.assertRaises(SystemExit):
                exec(update.INSTALL, {})
            self.assertEqual(script.read_bytes(), old)
            self.assertEqual(before.read_bytes(), old)
            before.unlink()
            script.write_bytes(b"# no pins")
            with patch.object(Path, "home", return_value=home), patch.object(
                    sys, "stdin", io.TextIOWrapper(io.BytesIO(source))), self.assertRaises(SystemExit):
                exec(update.INSTALL, {})
            self.assertEqual(script.read_bytes(), b"# no pins")


class StopTest(unittest.TestCase):
    def setUp(self):
        self.mock(os, "isatty", return_value=True)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "launch.json"
        self.status = self.root / "status.json"
        self.mock(launcher, "PLAN", self.plan)
        self.mock(launcher, "SOCK", self.root / "attic.sock")
        self.mock(launcher.socket, "gethostname", return_value="spark-head")
        self.mock(os, "getuid", return_value=1000, create=True)
        self.mock(Path, "home", return_value=self.root)
        fake_pwd = unittest.mock.Mock()
        fake_pwd.getpwuid.return_value.pw_dir = str(self.root)
        self.enterContext(patch.dict(sys.modules, {"pwd": fake_pwd}))
        self.states = {"tf-native.service": "active", "tf-vision.service": "active"}
        self.show = self.mock(launcher.sp, "check_output",
                              side_effect=lambda argv, **kw: self.states[argv[2]] + "\n")
        self.auth = ["sudo", "-v"]
        self.flush = ["sudo", "-n", "sysctl", "-w", "vm.drop_caches=2"]
        self.run = self.mock(launcher.sp, "run", side_effect=self.command)
        self.snapshot = launcher.memory_snapshot
        self.stats = self.mock(launcher, "memory_snapshot", side_effect=[
            {"MemFree": 1024, "Non-slab reclaimable": 2048},
            {"MemFree": 3072, "Non-slab reclaimable": 0}])
        self.clock = self.mock(launcher.time, "time", return_value=1000)
        self.sleep = self.mock(launcher.time, "sleep", side_effect=AssertionError("unexpected sleep"))
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def mock(self, obj, name, *args, **kwargs):
        return self.enterContext(patch.object(obj, name, *args, **kwargs))

    def command(self, argv, check):
        self.assertTrue(check)
        if argv == self.auth:
            return
        if argv == self.flush:
            self.assertTrue(all(s == "inactive" for s in self.states.values()))
            self.assertEqual(self.stats.call_count, 1)
        else:
            self.assertEqual(argv[:-1], ["sudo", "-n", "systemctl", "stop"])
            self.assertEqual(self.states[argv[-1]], "active")
            self.states[argv[-1]] = "inactive"

    def loan(self, updated, lent=0, draining=0):
        self.plan.write_text(json.dumps([[], {"TF_CUDA_CARVEOUT": "1",
                                              "TF_CUDA_CARVEOUT_SOURCE": "daemon"}]))
        self.status.write_text(json.dumps(dict(name="spark-attic", state="ready", validated=True,
                                              updated=updated, lent_mib=lent, draining_mib=draining)))

    def test_head_waits_for_return_and_reports_deltas(self):
        self.loan(999, lent=512)
        reports = iter([(1000, 0, 0), (1001, 0, 512), (1002, 0, 0)])

        def advance(seconds):
            self.clock.return_value += seconds
            self.loan(*next(reports))

        self.sleep.side_effect = advance
        launcher.cli(["stop"])
        self.assertEqual(self.sleep.call_count, 3)
        self.assertEqual([c.args[0] for c in self.run.call_args_list],
                         [self.auth, ["sudo", "-n", "systemctl", "stop", "tf-native.service"],
                          ["sudo", "-n", "systemctl", "stop", "tf-vision.service"], self.flush])
        self.assertIn("(+2.00)", self.out.getvalue())
        self.assertIn("(-2.00)", self.out.getvalue())

    def test_collected_worker_still_flushes(self):
        launcher.socket.gethostname.return_value = "spark-worker"
        self.states = {"tf-native.service": "inactive"}
        launcher.cli(["stop"])
        self.assertEqual([c.args[0] for c in self.run.call_args_list], [self.auth, self.flush])

    def test_local_no_flush_still_waits_for_fresh_attic_and_stops_vision(self):
        self.loan(999, lent=512)

        def returned(seconds):
            self.clock.return_value += seconds
            self.loan(1001)

        self.sleep.side_effect = returned
        launcher.cli(["stop", "--no-flush"])
        self.sleep.assert_called_once_with(1)
        self.assertTrue(all(v == "inactive" for v in self.states.values()))
        self.assertEqual(self.run.call_count, 3)
        self.stats.assert_not_called()
        self.assertNotIn(self.flush, [c.args[0] for c in self.run.call_args_list])

    def test_local_check_is_read_only(self):
        launcher.cli(["stop", "--check"])
        self.run.assert_not_called()
        self.stats.assert_not_called()
        self.sleep.assert_not_called()

    def test_worker_waits_for_attic_even_if_plan_was_removed(self):
        launcher.socket.gethostname.return_value = "spark-worker"
        self.states = {"tf-native.service": "active"}
        self.loan(1000, lent=512)
        self.plan.unlink()

        def returned(seconds):
            self.clock.return_value += seconds
            report = json.loads(self.status.read_text())
            report.update(updated=self.clock.return_value, lent_mib=0)
            self.status.write_text(json.dumps(report))

        self.sleep.side_effect = returned
        launcher.cli(["stop"])
        self.sleep.assert_called_once_with(1)
        self.assertFalse(self.plan.exists())
        self.assertEqual(self.run.call_args.args[0], self.flush)

    def test_peer_exits_between_probe_and_stop(self):
        def disappear(argv, check):
            if argv[-1] == "tf-native.service":
                self.states = dict.fromkeys(self.states, "inactive")
                raise launcher.sp.CalledProcessError(5, argv)
            self.command(argv, check)

        self.run.side_effect = disappear
        launcher.cli(["stop"])
        self.assertEqual(self.run.call_args.args[0], self.flush)

    def test_missing_unit_exit_code_with_active_service_aborts(self):
        self.run.side_effect = [None, launcher.sp.CalledProcessError(5, "systemctl")]
        with self.assertRaises(launcher.sp.CalledProcessError):
            launcher.cli(["stop"])
        self.stats.assert_not_called()

    def test_text_only_without_capture_or_sidecar(self):
        self.states["tf-vision.service"] = "inactive"
        launcher.cli(["stop"])
        self.assertEqual(self.run.call_args_list[1].args[0], ["sudo", "-n", "systemctl", "stop", "tf-native.service"])
        self.assertEqual(self.run.call_args.args[0], self.flush)

    def test_failed_stop_aborts(self):
        self.run.side_effect = [None, launcher.sp.CalledProcessError(1, "systemctl")]
        with self.assertRaises(launcher.sp.CalledProcessError):
            launcher.cli(["stop"])
        self.assertEqual(self.run.call_count, 2)
        self.stats.assert_not_called()

    def test_unknown_state_or_bus_failure_aborts(self):
        self.show.side_effect = ["", launcher.sp.CalledProcessError(1, "systemctl")]
        for error in (SystemExit, launcher.sp.CalledProcessError):
            with self.assertRaises(error):
                launcher.cli(["stop"])
        self.assertTrue(all(c.args[0] == self.auth for c in self.run.call_args_list))

    def test_restart_during_shutdown_aborts(self):
        self.run.side_effect = None  # Unit still active after the stop job.
        with self.assertRaisesRegex(SystemExit, "still running"):
            launcher.cli(["stop"])
        self.stats.assert_not_called()

    def test_drain_timeout_aborts(self):
        self.loan(1000, draining=512)
        self.mock(launcher.time, "monotonic", side_effect=[0, 61])
        with self.assertRaisesRegex(SystemExit, "Skipping cache flush"):
            launcher.cli(["stop"])
        self.stats.assert_not_called()

    def test_missing_attic_status_aborts(self):
        self.loan(999)
        self.status.unlink()
        with self.assertRaisesRegex(SystemExit, "Cannot read"):
            launcher.cli(["stop"])
        self.stats.assert_not_called()

    def test_invalid_return_confirmation_aborts(self):
        for args in [(1001,), (1000, False, 0), (1000, 0, -1)]:
            with self.subTest(args=args):
                self.loan(*args)
                with self.assertRaisesRegex(SystemExit, "Invalid"):
                    launcher.cli(["stop"])
                self.stats.assert_not_called()

    def test_disabled_attic_ignores_unrelated_loans(self):
        self.loan(1000, lent=512)
        self.plan.write_text(json.dumps([[], {"TF_CUDA_CARVEOUT": "0"}]))
        launcher.cli(["stop"])
        self.sleep.assert_not_called()
        self.assertEqual(self.run.call_args.args[0], self.flush)

    def test_flush_failure_propagates(self):
        self.states = dict.fromkeys(self.states, "inactive")
        self.run.side_effect = [None, launcher.sp.CalledProcessError(1, "sysctl")]
        with self.assertRaises(launcher.sp.CalledProcessError):
            launcher.cli(["stop"])
        self.assertEqual(self.stats.call_count, 1)

    def test_snapshot(self):
        data = "MemFree: 1024 kB\nMemAvailable: 4096 kB\nKReclaimable: 240 kB\nSReclaimable: 32 kB\n"
        with patch("builtins.open", mock_open(read_data=data)):
            self.assertEqual(self.snapshot(), {"MemFree": 1024, "MemAvailable": 4096,
                                                 "Non-slab reclaimable": 208})
