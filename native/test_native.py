"""Host-only regression tests for the transient launcher."""
import contextlib
import importlib.util
import io
import json
import os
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

    def test_pool_override(self):
        # Exercise both halves of systemd-run with no real service or GPU.
        env = dict(TF_TP_RANK="1", TF_TP_MASTER="peer", TF_TP_PORT="29571",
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


class StopTest(unittest.TestCase):
    def setUp(self):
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
