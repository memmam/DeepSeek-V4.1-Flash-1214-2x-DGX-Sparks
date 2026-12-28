"""Host-only regression tests for the transient launcher."""
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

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
