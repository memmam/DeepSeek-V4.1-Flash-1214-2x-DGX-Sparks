#!/usr/bin/env python3
"""One transient TensorFold rank per Spark. Run as your regular login user.
Capture once on BOTH hosts before Mia's ./stop.sh removes the containers.
Each start sizes an enabled daemon carveout from the local spark-attic status.
Optional: run vision-setup on the head once with the Mia checkout present.
Start locally as before, or run start --peers TARGET ... on rank 0.
Use start --config FILE for one SSH target per line in rank order.
Only the head starts vision. Coordinated starts forward --pool-tokens to every worker.
Use --vision for on-demand weights or --preload-vision to keep them resident.
Stop locally or with the same --peers or --config. Add --no-flush to skip vm.drop_caches=2.
Ctrl-C detaches logs only.
"""
import os
import sys
import time


def available():
    with open("/proc/meminfo") as f:
        return next(int(s.split()[1]) for s in f if s.startswith("MemAvailable:"))


def watch(fd):
    # Same thresholds as Mia's default memguard. Only signal our own rank.
    import signal
    import select

    poller = select.poll()
    poller.register(fd, select.POLLIN)
    low_since, hard = None, False
    while not poller.poll(250):
        kb = available()
        now = time.monotonic()
        if kb >= 2 * 1048576:
            low_since, hard = None, False
            continue
        if low_since is None:
            low_since = now
        if (hard and kb < 1048576) or now - low_since >= 4:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
            print(f"memguard stopped rank at {kb // 1024} MiB available", flush=True)
            return
        hard = kb < 1048576


# Keep the resident guard small and tied to the lifetime of the systemd unit.
if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "_guard":
    watch(int(sys.argv[2]))
    sys.exit()

import json
import socket
import subprocess as sp
from pathlib import Path

ROOT = Path.home() / "tensorfold-native"
STATE = ROOT / "trial"
PLAN = STATE / "launch.json"
SCRIPT = str(Path(__file__).resolve())
SOCK = Path("/run/spark-attic/attic.sock")
ATTIC_MAX_MIB = 2044  # Same ceiling as the recipe's default automatic sizing.
HOSTS = {"spark-head": ("0", "tensorfold-dsv41", "serve"),
         "spark-worker": ("1", "tf-dsv41", "follow")}
RECIPE = Path(__file__).resolve().parents[1]
if not (RECIPE / "tools/vision/vision_encoder.py").is_file():
    RECIPE = Path.home() / "DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks"
ENCODER = RECIPE / "tools/vision/vision_encoder.py"
VENV = ROOT / "vision-venv"
VISION_PY = VENV / "bin/python"
VISION_PORT = 18950


def require(ok, msg):
    if not ok:
        sys.exit(msg)


def attic_status():
    path = SOCK.with_name("status.json")
    try:
        status = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        sys.exit(f"Cannot read {path}: {err}. Check attic.service and retry.")
    require(isinstance(status, dict) and status.get("state") == "ready"
            and status.get("validated") is True, f"Attic is not ready or validated. Check {path}.")
    updated, interval = status.get("updated"), status.get("every_s", 10)
    require(type(updated) is int and type(interval) is int and interval > 0
            and abs(time.time() - updated) <= max(60, 4 * interval),
            f"Stale or invalid timestamp in {path}. Check attic.service and retry.")
    return status


def attic_mib():
    status = attic_status()
    path = SOCK.with_name("status.json")
    largest, free, size = (status.get(k) for k in ("largest_mib", "free_mib", "size_mib"))
    require(all(type(x) is int for x in (largest, free, size)) and 0 <= largest <= free <= size,
            f"Invalid block sizes in {path}.")
    require(largest >= 2, "No contiguous 2 MiB attic block available. Check outstanding loans and retry.")
    return str(min(largest, ATTIC_MAX_MIB) // 2 * 2)


def uses_attic(env):
    return env.get("TF_CUDA_CARVEOUT") == "1" and env.get("TF_CUDA_CARVEOUT_SOURCE") == "daemon"


def wait_for_loan():
    # Stop must work even if the plan or the model files have gone away.
    try:
        _, env = json.loads(PLAN.read_text())
        expected = uses_attic(env)
    except (OSError, ValueError, TypeError, AttributeError):
        expected = SOCK.exists() or SOCK.with_name("status.json").exists()
    if not expected:
        return

    print("Waiting for spark-attic to confirm the local loan has returned...", flush=True)
    stopped = int(time.time())
    deadline = time.monotonic() + 60
    while True:
        status = attic_status()
        loans = (status.get("lent_mib"), status.get("draining_mib"))
        require(status.get("name") == "spark-attic" and status["updated"] <= time.time()
                and all(type(x) is int and x >= 0 for x in loans),
                "Invalid spark-attic loan report. Skipping cache flush.")
        # Require a new report. The previous one could predate a short-lived loan.
        if status["updated"] > stopped and loans == (0, 0):
            return
        require(time.monotonic() < deadline,
                "No fresh confirmation from spark-attic after 60s. Skipping cache flush.")
        time.sleep(1)


def memory_snapshot():
    fields = {"MemFree", "MemAvailable", "KReclaimable", "SReclaimable"}
    with open("/proc/meminfo") as f:
        kb = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f) if k in fields}
    return {"MemFree": kb["MemFree"], "MemAvailable": kb["MemAvailable"],
            "Non-slab reclaimable": kb["KReclaimable"] - kb["SReclaimable"]}


def stop_local(worker, *, no_flush=False, verify=False, tag=None):
    units = ["tf-native.service"]
    if not worker:
        units.append("tf-vision.service")

    def state(unit):
        # show returns inactive for a transient unit already collected by systemd.
        value = sp.check_output(["systemctl", "show", unit, "-p", "ActiveState", "--value"],
                                text=True).strip()
        require(value, f"Cannot confirm state of {unit}. Skipping cache flush.")
        return value

    # Prompt before checking the units, never between the final check and the flush.
    if not verify:
        sp.run(["sudo", "-v"], check=True)
    stopped = ("inactive", "failed")
    for unit in units:
        # The peer can exit first. BindsTo can also remove the sidecar with the rank.
        if state(unit) in stopped:
            continue
        if tag:
            description = sp.check_output(["systemctl", "show", unit, "-p", "Description",
                                           "--value"], text=True).strip()
            if description != tag:
                if state(unit) in stopped:
                    continue
                sys.exit(f"Refusing to stop {unit} from a different launch.")
        if verify:
            continue
        try:
            sp.run(["sudo", "-n", "systemctl", "stop", unit], check=True)
        except sp.CalledProcessError as err:
            # systemctl returns 5 (EXIT_NOTINSTALLED) for a unit collected mid-stop.
            if err.returncode != 5 or state(unit) != "inactive":
                raise
    if verify:
        return
    wait_for_loan()
    require(all(state(unit) in stopped for unit in units),
            "Local service still running or restarted. Skipping cache flush.")
    if no_flush:
        print("Stopped. Left kernel caches intact (--no-flush).", flush=True)
        return
    print("Flushing host-wide reclaimable kernel caches (vm.drop_caches=2)...", flush=True)
    before = memory_snapshot()
    sp.run(["sudo", "-n", "sysctl", "-w", "vm.drop_caches=2"], check=True)
    after = memory_snapshot()
    for name, old in before.items():
        new = after[name]
        print(f"{name:22} {old / 1024:10.2f} -> {new / 1024:10.2f} MiB  ({(new - old) / 1024:+.2f})")


def world_size(env):
    # This model has eight output groups. The shipped recipe prepares TP2.
    world = env.get("TF_TP_WORLD")
    require(world in ("2", "4", "8") and env.get("TF_COMM_BACKEND") == "roce",
            "Expected a compatible RoCE plan for 2, 4 or 8 ranks. This recipe prepares 2.")
    return int(world)


def capture(info):
    conf = info["Config"]
    mounts = {m["Destination"]: m["Source"] for m in info["Mounts"] if m["Type"] == "bind"}
    cmd = list(conf["Cmd"])
    env = dict(x.split("=", 1) for x in conf["Env"]
               if x.startswith(("TF_", "TENSORFOLD_", "NCCL_", "MALLOC_", "HF_HUB_OFFLINE="))
               and not x.startswith(("TF_DSV41_VISION_", "TF_DSV41_PREPARED_WRITE=",
                                     "TF_CUDA_CARVEOUT_KEY=")))
    require(info["State"]["Running"], "Capture while the Docker rank is running.")
    world_size(env)
    for dest in ("/model", "/engram", "/assets", "/prepared", "/run/secrets/rank-secret"):
        require(dest in mounts, f"Missing bind mount for {dest}")
    if env.get("TF_CUDA_CARVEOUT") == "1":
        require(mounts.get("/etc/spark-attic/key") == "/etc/spark-attic/key" and
                env.get("TF_CUDA_CARVEOUT_SOCKET") == str(SOCK) and
                mounts.get("/run/spark-attic") == str(SOCK.parent), "Unexpected attic paths.")
    # Keep the prepared images readable and keep new writes out of Docker's state.
    paths = {key: mounts[key] for key in ("/model", "/engram", "/assets", "/prepared",
             "/run/secrets/rank-secret", "/run/secrets/tensorfold-api-key") if key in mounts}
    paths.update({"/opt/tensorfold": str(ROOT), "/cache": str(STATE / "cache"),
                  "/sessions": str(STATE / "sessions")})

    def host(value):
        for old, new in paths.items():
            if value == old or value.startswith(old + "/"):
                return new + value[len(old):]
        return value

    cmd[0] = str(ROOT / "bin" / Path(cmd[0]).name)
    if "--host" in cmd:
        cmd[cmd.index("--host") + 1] = "127.0.0.1"
    env.update(LD_LIBRARY_PATH=str(ROOT / "lib"), HOME=str(STATE),
               NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET")
    return [host(arg) for arg in cmd], {k: host(v) for k, v in env.items()}


def check(cmd, env, host):
    rank, binary, mode = HOSTS[host]
    require(rank in map(str, range(world_size(env))), f"Invalid configured rank for {host}.")
    require((binary, mode) == (("tensorfold-dsv41", "serve") if rank == "0" else ("tf-dsv41", "follow")),
            f"Invalid rank command for {host}.")
    require(env["TF_TP_RANK"] == rank and cmd[:2] == [str(ROOT / "bin" / binary), mode],
            f"Wrong rank or command for {host}.")
    if rank == "0":
        require("--host" in cmd and cmd[cmd.index("--host") + 1] == "127.0.0.1"
                and sum(v.startswith("--host=") or v == "--host" for v in cmd) == 1,
                "Expected a local API listener.")
    require(os.access(cmd[0], os.X_OK), f"Cannot execute {cmd[0]}")
    for d in [cmd[2], env["TF_DSV41_ASSETS"], env["TF_DSV41_ENGRAM_DIR"], env["TF_DSV41_PREPARED"]]:
        require(Path(d).is_dir() and os.access(d, os.R_OK | os.X_OK), f"Cannot read directory {d}")
    for file in [env["TF_TP_KERNEL_IMAGE"], env["TF_RANK_SECRET_FILE"]]:
        require(Path(file).is_file() and os.access(file, os.R_OK), f"Cannot read {file}")
    require(not (Path(env["TF_RANK_SECRET_FILE"]).stat().st_mode & 0o077),
            "Rank secret must be owner-only.")
    if "--api-key-file" in cmd:
        require(os.access(cmd[cmd.index("--api-key-file") + 1], os.R_OK), "Cannot read API key file.")


def unit_options(env, uid):
    props = ["LimitMEMLOCK=infinity", "LimitSTACK=67108864", "TimeoutStopSec=45",
             "NoNewPrivileges=yes", "PrivateTmp=yes", "ProtectSystem=strict",
             f"ReadWritePaths={STATE}", f"InaccessiblePaths=-/run/docker.sock -{Path.home()}/.ssh"]
    if env.get("TF_CUDA_CARVEOUT") == "1":
        require(SOCK.is_socket(), f"Missing {SOCK}")
        props.append("LoadCredential=attic-key:/etc/spark-attic/key")
        if not os.access(SOCK, os.W_OK):
            require(Path("/usr/bin/setfacl").exists(), "Install acl for temporary attic socket access.")
            require("system.posix_acl_access" not in os.listxattr(SOCK),
                    "Existing attic socket ACL needs manual review.")
            props += [f"ExecStartPre=+/usr/bin/setfacl -m u:{uid}:rw {SOCK}",
                      f"ExecStopPost=+/usr/bin/setfacl -x u:{uid},m {SOCK}"]
    return ["--property=" + p for p in props]


def vision_unit(cmd, env, uid, setup=False, *, preload=False):
    # Run only Mia's encoder in this venv. Do not mix its CUDA libraries with the rank's.
    require(ENCODER.is_file(), f"Missing {ENCODER}")
    require((Path(cmd[2]) / "model.safetensors.index.json").is_file(),
            f"Missing original vision checkpoint index under {cmd[2]}")
    if setup:
        import shutil
        require(shutil.which("uv"), "Install uv first: sudo pacman -S --needed uv")
        if not VISION_PY.exists():
            sp.run(["uv", "venv", "--python", "3.13", str(VENV)], check=True)
        sp.run(["uv", "pip", "install", "--python", str(VISION_PY), "--torch-backend=cu130",
                "torch==2.14.1+cu130", "numpy", "pillow", "safetensors>=0.8", "av"], check=True)
    require(os.access(VISION_PY, os.X_OK), "Run vision-setup on rank 0 first.")
    hidden = ["/run/docker.sock", str(Path.home() / ".ssh"), str(STATE), env["TF_RANK_SECRET_FILE"]]
    if "--api-key-file" in cmd:
        hidden.append(cmd[cmd.index("--api-key-file") + 1])
    args = ["sudo", "systemd-run", "--collect", "--service-type=exec", f"--uid={uid}",
            "--working-directory=/tmp", "-p", "MemoryMax=6G", "-p", "NoNewPrivileges=yes",
            "-p", "ProtectSystem=strict", "-p", "PrivateTmp=yes", "--setenv=HOME=/tmp",
            "-p", "InaccessiblePaths=" + " ".join("-" + p for p in hidden),
            "--setenv=MALLOC_ARENA_MAX=2", "--setenv=MALLOC_MMAP_THRESHOLD_=131072",
            "--setenv=MALLOC_TRIM_THRESHOLD_=131072", f"--setenv=VISION_PRELOAD={int(preload)}"]
    py = [str(VISION_PY), "-IBu"]
    if setup:
        # Warm up once in a throwaway service, before disrupting a working text server.
        args += ["--unit=tf-vision-check", "--wait", "--pipe"]
        py += ["-c", "import av, runpy, sys\nsys.argv.pop(0)\n"
               "encoder = runpy.run_path(sys.argv[0])\n"
               "encoder['load']()\nprint('CUDA warmup rows:', encoder['warmup']())"]
    else:
        args += ["--unit=tf-vision", "-p", "BindsTo=tf-native.service", "-p", "After=tf-native.service"]
    return args + py + [str(ENCODER), "--model", cmd[2], "--host", "127.0.0.1",
                        "--port", str(VISION_PORT), "--idle-unload-s", "0" if preload else "60",
                        "--cache-mib", "0"]


def api_port(cmd):
    return int(cmd[cmd.index("--port") + 1]) if "--port" in cmd else 8888


def health(port):
    import http.client
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        client.request("GET", "/health")
        response = client.getresponse()
        if response.status == 200:
            return json.load(response)
    except (OSError, http.client.HTTPException, ValueError):
        pass  # The API may not yet be listening.
    finally:
        client.close()
    return {}


def invocation():
    return sp.check_output(["systemctl", "show", "tf-native.service", "-p", "InvocationID",
                            "--value"], text=True).strip()


def startup_logs(cmd, worker, vision):
    sp.run(["sudo", "-v"], check=True)
    current = invocation()
    require(current and current != "0" * 32, "tf-native stopped. Check sudo journalctl -b -u tf-native")
    port = api_port(cmd)
    deadline = time.monotonic() + 600
    print("Following this launch only. Ctrl-C detaches the monitor.", flush=True)
    tail = b""
    # journalctl watches for the reader closing its pipe, even if no more logs arrive.
    with sp.Popen(["sudo", "-n", "journalctl", "--no-pager", "-b", "-o", "cat", "-n", "all", "-f",
                   "_SYSTEMD_INVOCATION_ID=" + current], stdout=sp.PIPE) as log:
        os.set_blocking(log.stdout.fileno(), False)
        while time.monotonic() < deadline:
            time.sleep(1)
            chunk = log.stdout.read(1024 * 1024)
            if chunk:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                if worker and b"loaded, following rank 0" in tail + chunk:
                    return
                tail = chunk[-64:]
            require(log.poll() is None, "Journal closed. Check sudo journalctl -b -u tf-native")
            require(invocation() == current, "tf-native exited or restarted. Check sudo journalctl -b -u tf-native")
            if worker:
                continue
            if vision:
                require(sp.run(["systemctl", "is-active", "--quiet", "tf-vision"]).returncode == 0,
                        "Encoder exited. Check sudo journalctl -b -u tf-vision")
            status = health(port)
            if status.get("status") == "ok" and (not vision or status.get("vision") == "ok"):
                print(f"TensorFold ready on 127.0.0.1:{port} (vision: {status.get('vision', 'off')})")
                return
            if vision and status.get("status") == "ok" and status.get("vision") in (None, "off"):
                sys.exit("TensorFold is serving text but did not enable its vision bridge.")
    sys.exit("Readiness timed out. Check sudo journalctl -b -u tf-native -u tf-vision")


def peer_list(targets, config):
    import ipaddress
    import re

    if config is not None:
        lines = Path(config).expanduser().read_text(encoding="utf-8").splitlines()
        targets = [s for line in lines if (s := line.partition("#")[0].strip())]
    if targets is None:
        return ()
    require(1 <= len(targets) <= 7, "Supply 1 to 7 worker SSH destinations, excluding the head.")
    seen = set()
    for target in targets:
        user, at, address = target.rpartition("@")
        require(not at or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", user),
                "Invalid SSH username in worker list.")
        try:
            require("%" not in address, "Use an SSH alias for scoped addresses.")
            key = str(ipaddress.ip_address(address))
        except ValueError:
            require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", address)
                    and not re.fullmatch(r"[0-9.]+", address),
                    "Use one IP address or SSH alias per worker, optionally prefixed by user@.")
            key = address.lower().rstrip(".")
        require(key not in seen, f"Duplicate worker: {address}")
        seen.add(key)
    return tuple(targets)


def agreement(env, rank):
    # Only non-secret settings shared by the ranks. The SSH address can be on
    # a different network from the captured RoCE rendezvous.
    for key in ("TF_TP_MASTER", "TF_TP_PORT"):
        require(env.get(key), f"Missing {key} in the captured plan.")
    fields = ("TF_TP_WORLD", "TF_TP_MASTER", "TF_TP_PORT", "TF_DSV41_POOL_TOKENS",
              "TF_DSV41_CONTEXT", "TF_DSV41_KV_SPLIT", "TF_DSV41_OWN_PREFILL", "TF_DSV41_PF_OVERLAP")
    return {"TF_TP_RANK": str(rank), **{k: env.get(k) for k in fields}}


def remote(target, args, *, prompt):
    import shlex

    # The remote login runs its own copy with its own plan, credentials and attic.
    command = 'exec python3 -I "$HOME/spark-native.py" ' + shlex.join(args)
    ssh = ["ssh", "-t" if prompt else "-T", "-oBatchMode=yes", "-oConnectTimeout=10",
           "-oServerAliveInterval=5", "-oServerAliveCountMax=3", "--", target, command]
    try:
        sp.run(ssh, check=True, stdin=None if prompt else sp.DEVNULL)
    except sp.CalledProcessError as err:
        sys.exit(f"Command failed on {target} (exit {err.returncode}). Check SSH and the remote launcher.")


def cancel_launch(tag):
    # A partial start must never flush caches or stop a pre-existing unit.
    def owning_tag():
        return sp.check_output(["systemctl", "show", "tf-native.service", "-p", "Description",
                                "--value"], text=True).strip()

    if owning_tag() == tag:
        sp.run(["sudo", "-v"], check=True)
        if owning_tag() == tag:
            sp.run(["sudo", "-n", "systemctl", "stop", "tf-native.service"], check=True)


def stop_settings(host, world):
    # Shutdown must not depend on the model files, available RAM or a free loan.
    # The private hostname binding still identifies the rank if its plan is gone.
    settings = {"TF_TP_RANK": HOSTS[host][0], "TF_TP_WORLD": str(world)}
    require(world in (2, 4, 8), "Supply the worker list used for startup (1, 3 or 7 peers).")
    try:
        _, env = json.loads(PLAN.read_text())
    except FileNotFoundError:
        return settings
    require(isinstance(env, dict) and all(env.get(k) == v for k, v in settings.items()),
            f"{host}: worker count or rank differs from the saved plan. Check your peer list.")
    for key in ("TF_TP_MASTER", "TF_TP_PORT"):
        if env.get(key):
            settings[key] = env[key]
    return settings


def stop_group(host, peers, *, no_flush, verify, tag):
    settings = stop_settings(host, len(peers) + 1)
    stop_local(False, verify=True, tag=tag)
    jobs = []
    for rank, target in enumerate(peers, 1):
        expected = {**settings, "TF_TP_RANK": str(rank)}
        args = ["stop", "--expect", json.dumps(expected, separators=(",", ":"))]
        if no_flush:
            args.append("--no-flush")
        if tag:
            args += ["--launch-id", tag]
        print(f"Checking rank {rank} on {target} for shutdown...", flush=True)
        remote(target, [*args, "--check"], prompt=False)
        jobs.append((target, args))
    if verify:
        print("Shutdown checks passed. No services stopped or caches flushed.")
        return

    # Close the API first. A follower may exit as a result. Still visit every
    # host for loan confirmation and the selected cache policy.
    failed = []
    for target, args in [(None, None), *jobs]:
        print(f"Stopping {target or host}...", flush=True)
        try:
            if target is None:
                stop_local(False, no_flush=no_flush, tag=tag)
            else:
                remote(target, args, prompt=True)
        except (SystemExit, OSError, sp.SubprocessError, ValueError, KeyError) as err:
            failed.append(target or host)
            print(f"Shutdown failed on {target or host}: {err}", file=sys.stderr)
    require(not failed, "Incomplete shutdown. Check " + ", ".join(failed))


def start_group(peers, env, pool_tokens, verify, launch_head, *, managed_tag=None):
    import secrets

    world = world_size(env)
    require(len(peers) == world - 1,
            f"Captured TP{world} needs {world - 1} worker(s), got {len(peers)}. "
            "Adding SSH targets cannot reshard a prepared model.")
    jobs = []
    for rank, target in enumerate(peers, 1):
        args = ["start", "--expect", json.dumps(agreement(env, rank), separators=(",", ":"))]
        if pool_tokens is not None:
            args += ["--pool-tokens", str(pool_tokens)]
        print(f"Checking rank {rank} on {target}...", flush=True)
        # Older launchers reject tagged checks. Detect them before a benchmark
        # that requires coordinated shutdown starts any services.
        check_args = [*args, "--check"]
        if managed_tag:
            check_args += ["--launch-id", managed_tag]
        remote(target, check_args, prompt=False)
        jobs.append((target, args))
    if verify:
        print(f"All {world} ranks passed preflight. No services started.")
        return

    sp.run(["sudo", "-v"], check=True)
    tag = managed_tag or "spark-native-" + secrets.token_hex(16)
    attempted = []
    try:
        for target, args in jobs:
            print(f"Starting worker on {target}...", flush=True)
            attempted.append(target)
            remote(target, [*args, "--launch-id", tag], prompt=True)
        launch_head(tag)
    except (OSError, sp.SubprocessError, ValueError, KeyError, SystemExit, KeyboardInterrupt):
        print("Launch interrupted. Checking this launch's units for cleanup...", file=sys.stderr)
        for target in [None, *reversed(attempted)]:
            try:
                if target is None:
                    cancel_launch(tag)
                else:
                    remote(target, ["_cancel", "--launch-id", tag], prompt=True)
            except (OSError, sp.SubprocessError, SystemExit) as err:
                print(f"Check tf-native.service on {target or 'this host'}: {err}", file=sys.stderr)
        raise


def main(action, vision=False, pool_tokens=None, peers=(), verify=False, expected=None, tag=None,
         no_flush=False, *, preload_vision=False):
    vision = vision or preload_vision
    host = socket.gethostname().split(".")[0]
    uid = os.getuid()
    import pwd
    require(host in HOSTS and uid != 0 and Path.home() == Path(pwd.getpwuid(uid).pw_dir),
            "Use your normal login on a configured Spark, without sudo.")
    require(not any(c.isspace() or c == "%" for c in str(Path.home())),
            "The systemd paths require a home directory without whitespace or percent signs.")
    worker = HOSTS[host][0] != "0"
    require(not peers or not worker, "Only rank 0 can control peers.")
    # A failed sudo conversation can count towards pam_faillock even when
    # no password was entered. Reject before contacting workers or sudo.
    # The optional local installer defines CONTROL and replaces the prompt
    # sites with noninteractive calls to the restricted helper.
    if verify and not globals().get("CONTROL"):
        print(f"{host}: checking the plan only. This launcher requires a terminal for {action}.",
              file=sys.stderr)
    if not verify and not os.isatty(0):
        if action in ("capture", "vision-setup"):
            sys.exit(f"{host}: {action} needs an interactive terminal.")
        if action in ("start", "stop", "logs", "_cancel"):
            require(globals().get("CONTROL"),
                    f"{host}: no terminal and no passwordless launcher. "
                    "Set up passwordless controls interactively before a detached job.")
    if action == "_cancel":
        return cancel_launch(tag)
    require(not worker or not (vision or action.startswith("vision-")),
            "Vision runs on rank 0. Use plain start on workers.")
    if action == "stop":
        if peers:
            return stop_group(host, peers, no_flush=no_flush, verify=verify, tag=tag)
        if expected is not None:
            require(worker, "An SSH target resolved to the head instead of a worker.")
            actual = stop_settings(host, int(expected["TF_TP_WORLD"]))
            require(all(expected[k] == actual[k] for k in expected.keys() & actual.keys()),
                    f"{host}: wrong worker rank or rendezvous for shutdown.")
        return stop_local(worker, no_flush=no_flush, verify=verify, tag=tag)
    os.umask(0o077)
    candidate = PLAN.with_suffix(".pending")
    if action == "capture":
        info, = json.loads(sp.check_output(["docker", "container", "inspect", "dsv41-1017-exl3-tf"]))
        cmd, env = capture(info)
        check(cmd, env, host)
        for name in ("cache", "sessions"):
            (STATE / name).mkdir(parents=True, exist_ok=True)
        candidate.write_text(json.dumps([cmd, env]))
    else:
        if action != "_check":
            require(PLAN.exists() and not candidate.exists(), "Complete capture on this Spark first.")
        cmd, env = json.loads((candidate if action == "_check" else PLAN).read_text())
        check(cmd, env, host)
    # Preflight before systemd-run, then refresh when the service reloads the plan.
    if action in ("start", "_serve") and uses_attic(env):
        env["TF_CUDA_CARVEOUT_MIB"] = attic_mib()
    if pool_tokens is not None:
        unit = 256 * world_size(env)
        require(action in ("start", "_serve") and 0 < pool_tokens < 2**64 and pool_tokens % unit == 0,
                f"Use a positive multiple of {unit} for --pool-tokens on every rank.")
        env["TF_DSV41_POOL_TOKENS"] = str(pool_tokens)
    if expected is not None:
        require(action == "_serve" or worker, "An SSH target resolved to the head instead of a worker.")
        actual = agreement(env, env["TF_TP_RANK"])
        mismatch = [k for k in actual if expected.get(k) != actual[k]]
        require(not mismatch, f"{host}: mismatched launch settings: {', '.join(mismatch)}.")
    if action == "vision-setup":
        sp.run(vision_unit(cmd, env, uid, setup=True), check=True)
        return
    if action == "vision-test":
        port = api_port(cmd)
        require(health(port).get("vision") == "ok", "Start the head with --vision and wait for readiness.")
        args = [sys.executable, "tools/vision_order.py", "--url", f"http://127.0.0.1:{port}"]
        for option, flag in (("--name", "--model"), ("--api-key-file", "--api-key-file")):
            if option in cmd:
                args += [flag, cmd[cmd.index(option) + 1]]
        os.environ.pop("API_KEY", None)  # Use only the captured server's key file, if any.
        sys.exit(sp.run(args, cwd=RECIPE).returncode)
    if action == "logs":
        settings = sp.check_output(["systemctl", "show", "tf-native.service", "-p", "Environment",
                                    "--value"], text=True)
        startup_logs(cmd, worker, "TF_DSV41_VISION_ADDR=" in settings)
        return
    if action in ("capture", "start"):
        test = action == "capture"
        opts = unit_options(env, uid)
        if test:
            opts += ["--wait", "--pipe"]
        else:
            require(available() >= 110 * 1048576, "Under 110 GiB available. Stop the running ranks first.")
        if vision:
            sidecar = vision_unit(cmd, env, uid, preload=preload_vision)
            # A legacy passwordless helper only knows how to start the lazy encoder.
            # Check this before dispatching any worker, including on --check.
            if preload_vision and (control := globals().get("CONTROL")):
                sp.run([*control, "check", "preload"], check=True)
            opts.append(f"--setenv=TF_DSV41_VISION_ADDR=127.0.0.1:{VISION_PORT}")
        if peers or expected is not None or verify:
            for name in (["tf-native", "tf-vision"] if vision else ["tf-native"]):
                state = sp.check_output(["systemctl", "show", name + ".service", "-p",
                                         "ActiveState", "--value"], text=True).strip()
                require(state in ("inactive", "failed"), f"{host}: {name} is not stopped.")
        if verify and not peers:
            print(f"{host} rank {env['TF_TP_RANK']} passed preflight.")
            return

        # systemd re-reads the local plan. Recheck the agreed settings in that process.
        def launch(launch_id):
            service_args = ["_check" if test else "_serve"]
            if pool_tokens is not None:
                service_args += ["--pool-tokens", str(pool_tokens)]
            extra = []
            if launch_id:
                extra = ["--description=" + launch_id, "--expand-environment=no"]
                contract = expected if worker else agreement(env, 0)
                service_args.extend(["--expect", json.dumps(contract, separators=(",", ":"))])
            sp.run(["sudo", "systemd-run", "--unit=tf-native", "--collect", "--service-type=exec",
                    f"--uid={uid}", f"--working-directory={STATE}", *opts, *extra,
                    "/usr/bin/python3", "-IS", SCRIPT, *service_args], check=True)
            if vision:
                if launch_id:
                    sidecar[2:2] = ["--description=" + launch_id]
                sp.run(sidecar, check=True)
            # A benchmark owns its startup through readiness. If that fails,
            # roll back its tagged units. Manual launches keep Ctrl-C detach.
            if peers and tag:
                startup_logs(cmd, False, vision)

        if peers:
            start_group(peers, env, pool_tokens, verify, launch, managed_tag=tag)
            if verify or tag:
                return
        else:
            launch(tag)
        if test:
            candidate.replace(PLAN)
            print("PASS. Captured local rank. Docker is still running.")
        elif worker:
            print(f"Worker rank {env['TF_TP_RANK']} launched." + ("" if tag else " Start rank 0 now."))
        else:
            startup_logs(cmd, False, vision)
        return

    require("INVOCATION_ID" in os.environ, "Use start to run the service.")
    print(f"{host} rank {env['TF_TP_RANK']}   master {env['TF_TP_MASTER']}:{env['TF_TP_PORT']}   "
          f"RoCE {env['TF_TP_ROCE_HCA']}   attic {env.get('TF_CUDA_CARVEOUT_MIB', '0')} MiB   "
          f"pool {env.get('TF_DSV41_POOL_TOKENS', 'default')}",
          flush=True)
    if env.get("TF_CUDA_CARVEOUT") == "1":
        env["TF_CUDA_CARVEOUT_KEY_FILE"] = os.environ["CREDENTIALS_DIRECTORY"] + "/attic-key"
        require(os.access(SOCK, os.W_OK), "Cannot connect to attic socket.")
        require(os.access(env["TF_CUDA_CARVEOUT_KEY_FILE"], os.R_OK), "Missing attic credential.")
    if action == "_check":
        for d in (cmd[2], env["TF_DSV41_ASSETS"], env["TF_DSV41_ENGRAM_DIR"], env["TF_DSV41_PREPARED"]):
            for path in Path(d).rglob("*"):
                mask = os.R_OK | (os.X_OK if path.is_dir() else 0)
                require(os.access(path, mask), f"Not readable by this user: {path}")
        require(hasattr(os, "pidfd_open"), "Python lacks pidfd support for the memory guard.")
        os.execve(ROOT / "bin/tensorfold-dsv41", ["tensorfold-dsv41", "--version"],
                  {**os.environ, **env})
    require(available() >= 110 * 1048576, "Under 110 GiB available.")
    # The engine replaces this launcher. A pidfd keeps the watchdog scoped to this PID.
    fd = os.pidfd_open(os.getpid())
    sp.Popen(["/usr/bin/python3", "-IS", SCRIPT, "_guard", str(fd)], pass_fds=(fd,))
    os.close(fd)
    os.execve(cmd[0], cmd, {**os.environ, **env})


def cli(argv):
    import argparse
    import re

    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        usage="%(prog)s start [--vision] [--preload-vision] [--pool-tokens N] [--peers TARGET ... | --config FILE] [--check]\n"
              "       %(prog)s stop [--no-flush] [--peers TARGET ... | --config FILE] [--check]\n"
              "       %(prog)s capture | vision-setup | logs | vision-test",
        epilog="Without peers, start and stop are local. Stop normally runs vm.drop_caches=2 on each host.")
    parser.add_argument("action", choices=("capture", "vision-setup", "start", "stop", "logs", "vision-test",
                                           "_check", "_serve", "_cancel"), metavar="action")
    parser.add_argument("--vision", action="store_true", help="Start vision on the head with on-demand weights")
    parser.add_argument("--preload-vision", action="store_true",
                        help="Enable vision on the head and keep weights loaded until stop (implies --vision)")
    parser.add_argument("--pool-tokens", type=int, metavar="N",
                        help="Override shared KV tokens for one launch (multiple of 256 times the rank count).")
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument("--peers", nargs="+", metavar="TARGET",
                              help="Control workers by SSH in rank order. Omit the head. Up to 7 targets.")
    destinations.add_argument("--config", metavar="FILE",
                              help="Read worker destinations from a file, one per line in rank order.")
    parser.add_argument("--check", action="store_true", help="Check start or stop without changing services or caches.")
    parser.add_argument("--no-flush", action="store_true",
                        help="Stop and wait for loan return on every selected host without dropping caches.")
    parser.add_argument("--expect", help=argparse.SUPPRESS)
    parser.add_argument("--launch-id", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.vision or args.preload_vision) and args.action != "start":
        parser.error("--vision and --preload-vision are only valid with start")
    if args.pool_tokens is not None and args.action not in ("start", "_serve"):
        parser.error("--pool-tokens is only valid with start")
    group = bool(args.peers) or args.config is not None
    if (group or args.check) and args.action not in ("start", "stop"):
        parser.error("--peers, --config and --check are only valid with start or stop")
    if args.no_flush and args.action != "stop":
        parser.error("--no-flush is only valid with stop")
    if args.launch_id is not None and not re.fullmatch("spark-native-[0-9a-f]{32}", args.launch_id):
        parser.error("Invalid launch ID")
    if args.expect is not None:
        if (args.action not in ("start", "stop", "_serve") or args.vision or args.preload_vision or group
                or (args.action == "start" and not args.check and not args.launch_id)
                or (args.action == "_serve" and args.launch_id)):
            parser.error("Invalid internal rank request")
        args.expect = json.loads(args.expect)
        if not isinstance(args.expect, dict):
            parser.error("Expected rank settings")
    elif not group and (args.action == "_cancel") != bool(args.launch_id):
        parser.error("Invalid internal cleanup request")
    main(args.action, args.vision, args.pool_tokens, peer_list(args.peers, args.config),
         args.check, args.expect, args.launch_id, args.no_flush, preload_vision=args.preload_vision)


if __name__ == "__main__":
    try:
        cli(sys.argv[1:])
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, KeyError, ValueError, sp.CalledProcessError) as err:
        sys.exit(f"Native command failed: {err}")
