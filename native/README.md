# Native TensorFold on two Arch Linux ARM Sparks

This fork can run both ranks as transient systemd services after a one-time Docker build and capture. [spark-native.py](spark-native.py) keeps the prepared weights, assets and Engram files in place. Only the executable runtime and two libraries need copying. Normal `start.sh` and `stop.sh` commands still manage Docker.

The original pair ran a 64 KiB kernel with two RoCE rails, one combined Ethernet channel per rail and the 512 MiB display reservation. See [the Arch host scripts](https://github.com/memmam/arch-dgx-spark-scripts) for setup, the headless service, recovery and measurements. The names `spark-head` (rank 0) and `spark-worker` (rank 1) are examples. On both hosts, edit the two keys in `HOSTS` in a **private copy** of [spark-native.py](spark-native.py) to match your short hostnames. Keep the rank numbers, binaries and commands paired.

## Starting from a working Docker recipe

Use this fork's [quick start](../README.md#quick-start) on the head. Use the default container name, set `VISION_ON_WORKER=0` for the optional local encoder, and keep the API private with `HOST=127.0.0.1`. If you want to require [spark-attic](https://github.com/bertholomus/spark-attic), set `SPARK_ATTIC=1` before Docker startup. An automatic launch that skipped attic captures a plan with attic off. Use the default socket and key paths. Verify the engine can serve before continuing.

Use the same regular login you used for the recipe. It needs access to Docker for capture, sudo for systemd, Python 3 with pidfd support, the NVIDIA driver and userspace libraries, and rdma-core with the mlx5 provider. Install `acl` if the launcher needs temporary access to the attic socket. Keep the recipe checkout on the head. The worker only needs [the launcher](spark-native.py) from this fork. Run these examples from a directory containing the launcher, or copy it to `~/spark-native.py`.

**Already using the native launcher?** [Update both copies from the head](#update-both-copies-from-the-head) and skip to [launch](#launch). Keep your runtime and local plan. Docker is only needed again for a new capture or build.

### Stage the runtime on both nodes

Leave both recipe containers running. Use a fresh destination on each host. The following paths match the CUDA 13.3 image used here. If an image changes, check the actual paths inside that container. Keep CUDA driver, NVML, RDMA, libc and the dynamic loader from Arch.

```bash
(
    set -eu
    ctr=dsv41-1017-exl3-tf
    root="$HOME/tensorfold-native"
    mkdir -m 700 "$root"
    docker cp "$ctr:/opt/tensorfold/." "$root/"
    mkdir -p "$root/lib"
    docker cp -L "$ctr:/usr/lib/aarch64-linux-gnu/libnccl.so.2" "$root/lib/libnccl.so.2"
    docker cp -L "$ctr:/usr/local/cuda-13.3/targets/sbsa-linux/lib/libcublasLt.so.13" "$root/lib/libcublasLt.so.13"
    LD_LIBRARY_PATH="$root/lib" python3 - <<'PY'
import ctypes
for lib in ("libcuda.so.1", "libnvidia-ml.so.1", "libnccl.so.2", "libcublasLt.so.13",
            "libibverbs.so.1", "libmlx5.so.1", "libtfgrammar.so"):
    ctypes.CDLL(lib)
    print("Loaded", lib)
PY
)
```

The 1017 container name is also the 1214 recipe default. A failed copy can leave a partial directory. Inspect it before retrying. Keep the private runtime, credentials and captures out of Git.

### Capture both ranks before stopping Docker

On **each** node, as the recipe user, run

```bash
python3 spark-native.py capture
```

Wait for both to print `PASS`. Capture checks the rank, local bind mounts, readability, loopback listener and executable startup. It stores a local command and environment in `~/tensorfold-native/trial/launch.json`. This file can contain sensitive settings. Keep it private. Do not copy the plan between ranks. Keep the recipe's owner-only rank secret and optional API key in place. A failed check can leave `trial/launch.pending`. Correct the cause and repeat capture before trying to serve.

Now run `./stop.sh` from the recipe root on the head. Leave the prepared data, original model, vision files and secret files on disk. Docker and containerd may stay off during native inference.

## Launch

### Start the pair from the head

Install the same launcher revision on both hosts, with each host's private `HOSTS` mapping. Workers use `~/spark-native.py`. Run as the regular recipe user on rank 0. Use a verified SSH destination that works in batch mode. An IP address, an SSH alias or `user@address` works. The destination can use the management network. TensorFold still uses its captured RoCE addresses.

With both services stopped, substitute your worker for the example address. The first command checks the launch without starting services or asking for sudo. The second repeats those checks, starts the worker, then starts the head and follows readiness. SSH allocates a terminal for worker sudo prompts when run interactively.

```bash
python3 ~/spark-native.py start --peers 192.0.2.2 --vision --pool-tokens 1499136 --check
python3 ~/spark-native.py start --peers 192.0.2.2 --vision --pool-tokens 1499136
```

Alternatively, put the workers in a private file on the head. Use one destination per line, in rank order starting with rank 1. Omit the head. Blank lines and `#` comments are allowed. The launcher only reads the file when you pass `--config`.

```bash
mkdir -p ~/.config/spark-native
printf '%s\n' '192.0.2.2' > ~/.config/spark-native/peers.conf
python3 ~/spark-native.py start --config ~/.config/spark-native/peers.conf --vision --pool-tokens 1499136
```

Each worker checks its own rank, runtime files, available memory and optional attic loan. The launcher compares the rank count, rendezvous, context, effective pool and selected engine settings before dispatch. It forwards the pool override and keeps vision on the head. It never copies a plan, key or secret over SSH. A successful check cannot guarantee GPU readiness or sudo access.

The stock launcher needs an interactive terminal for commands that may prompt. Without one it exits before requesting credentials or dispatching work. A failed password prompt can count toward an account lockout even when nobody enters a password. For unattended runs, verify that the restricted passwordless controls are installed on every host. If a check reports that a host requires a terminal, resolve that on the named host before starting a detached batch.

If a command fails while starting the services, the launcher attempts to stop only units tagged with this launch ID. Cleanup does not flush caches. A lost connection can prevent cleanup. For manual starts, Ctrl-C detaches once the head starts following logs. If readiness fails later, inspect `tf-native.service` on each host.

**Rank counts.** The launcher accepts up to seven destinations, ordered by rank. This fork's [configuration](../scripts/config.sh) and [Engram preparation](../scripts/prepare.sh) build **two ranks**, so use exactly one worker with those captures. Listing more addresses cannot repartition the weights. Four or eight ranks require independently prepared compatible model assets, engine, network and captures. Give each additional worker its own rank string with `tf-dsv41` and `follow` in its private `HOSTS` entry. The pool increment is 256 tokens per rank. The pinned engine's [native prefill checks](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/block_admission.zig) exclude the default native prefill profile at eight ranks for this model. Only launcher behavior has been simulated at larger sizes.

### Update both copies from the head

For existing private launchers in `~/spark-native.py`, run [update-launcher.py](update-launcher.py) from a clean, updated checkout of this fork on the head. Replace the example with the worker's SSH destination. The helper sends the adjacent public launcher to the worker. It preserves each host's own literal `HOSTS` dictionary and backs up each changed file beside it. It skips locally patched `spark-native-ctl` launchers to preserve their passwordless setup. If a setup backup exists but the patch is missing, it stops for repair on that host. Other local code edits remain in the backup. It leaves services and capture files alone. If a host fails, correct the error and rerun before launching.

```bash
python3 native/update-launcher.py login@192.0.2.2
```

### Start locally

Without `--peers` or `--config`, startup is still local. Start the **worker** first, then the **head** in a second terminal. Use this command on each host.

```bash
python3 spark-native.py start
```

The worker command returns after launching its unit. The head follows only the current invocation until the API is ready. Use `python3 spark-native.py logs` to reattach or Ctrl-C to detach. The service continues after logout. The API listens on loopback, normally port 8888.

### Stop and reclaim memory

From rank 0, use the same ordered worker list as for startup. Choose one of these alternatives. The first leaves both hosts' caches in place for the next load. The second requests a flush on both.

```bash
python3 ~/spark-native.py stop --peers 192.0.2.2 --no-flush
python3 ~/spark-native.py stop --peers 192.0.2.2
```

You can replace `--peers 192.0.2.2` with `--config ~/.config/spark-native/peers.conf` in either command. Add `--check` to validate the targets without stopping services, waiting for loans or flushing caches.

The launcher checks the rank order and available plan details before making changes. It stops the head and its optional vision service first. It visits every worker even if the peer exit already stopped its service. Each host asks for sudo credentials if needed. When spark-attic is enabled, both modes wait up to 60 seconds for a fresh status report with zero lent and draining MiB and recheck that the services are down. A missing plan falls back to the private hostname binding and local attic files.

With `--no-flush`, shutdown ends there. Otherwise each host runs `sudo -n sysctl -w vm.drop_caches=2` once. For a fresh-boot and reload comparison, apply `--no-flush` when ending the **fresh** run. Reboot separately for the pair that uses the default flush.

If a worker is unreachable during preflight, the group stays unchanged. Once shutdown starts, a failure on one host does not skip the remaining workers. A failed service check, loan check or sysctl returns an error. Check the reported hosts before reloading. To finish locally, run `python3 ~/spark-native.py stop` or `python3 ~/spark-native.py stop --no-flush` on each unfinished host, using the same cache policy.

**The flush is host-wide.** It requests reclamation from kernel caches including NVIDIA's reusable memory pools and filesystem metadata. It leaves pooling enabled and omits the page-cache drop flag. Other workloads may need to rebuild cached metadata. The report shows before and after values for free, available and non-slab reclaimable memory. Some freed pages were already counted as available.

Stop both ranks before returning to Docker or swapping binaries. These transient units do not autostart after reboot.

### Optional vision on the head

With `uv` installed and the original model index available, run `python3 spark-native.py vision-setup` once on the head. It creates a separate Python 3.13 environment, installs the encoder dependencies and runs a CUDA warmup. The launcher finds the encoder relative to this checkout or in `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` when used standalone.

Start the worker normally. On the head, use the commands below in place of a text-only start.

```bash
python3 spark-native.py start --vision
python3 spark-native.py vision-test
sudo journalctl -b -u tf-vision -n 20 --no-pager
```

The encoder listens on 127.0.0.1 port 18950. Choose a mode on the head for each launch. Workers always run without an encoder.

| Start option | Weight loading | Idle behavior |
| --- | --- | --- |
| Neither flag | Text only | No encoder service |
| `--vision` | First image request | The encoder checks every 30 seconds and releases weights after more than 60 seconds idle. The process stays alive. |
| `--preload-vision` | Before the encoder starts listening | Weights stay resident until the encoder stops. This implies `--vision`. |

For a comparison with the standard Docker pool and preloaded vision on the head, use the following commands from rank 0. Keep clocks, page size, attic configuration and test inputs matched across runs.

```bash
python3 ~/spark-native.py start --peers 192.0.2.2 --preload-vision --pool-tokens 1572864 --check
python3 ~/spark-native.py start --peers 192.0.2.2 --preload-vision --pool-tokens 1572864
# Run the benchmark after TensorFold reports vision ready.
python3 ~/spark-native.py stop --peers 192.0.2.2 --no-flush
```

To isolate the effect of vision residency, use the same pool size in both runs and change only the vision flag. Preloading leaves the embedding cache disabled and does not run a synthetic image warmup. The separate `vision-setup` check warms up a temporary process. A passwordless head also needs its installed helper to support preload. The launcher checks that capability before starting workers.

### KV pool and display memory

The native launcher reads `/run/spark-attic/status.json` independently on each host for enabled daemon plans. It checks readiness and freshness twice, before starting the unit and again inside it. It requests the largest contiguous block rounded down to even MiB, capped at 2044 MiB. A stale or unusable block stops the launch. After stopping a previous rank, wait for its loan to return. This memory belongs to the display reservation and never adds to Linux MemTotal.

Use the same `--pool-tokens` value on both ranks, in multiples of 512. The flag affects one launch. The captured default returns when you omit it. Keep `KV_SPLIT=0` for the figures below. The 1,048,576-token per-request limit is independent of the shared capacity available to four slots.

| Shared tokens | KV in loan | KV outside loan per rank | Evidence |
| ---: | ---: | ---: | --- |
| 1,572,864 | 438 MiB | 2,247 MiB | Original rank 0 log, one of eight tensors |
| 1,499,136 | 511 MiB | 2,047 MiB | Rank 0 log with 512 MiB loan, two tensors |
| 1,493,504 | 509 MiB | 2,039 MiB | Calculated alternative if either loan is 510 MiB |

TensorFold truncates each printed value. At 1,499,136 tokens the two tensors use approximately 511.92 MiB. The smaller pool trades 73,728 shared tokens for about 200 MiB less KV outside the loan per rank. For that experiment start the worker with `python3 spark-native.py start --pool-tokens 1499136`, then the head with `python3 spark-native.py start --vision --pool-tokens 1499136`.

Check placement on **both** hosts. Verify the actual transport and measured headroom under your workload.

```bash
sudo journalctl -b -u tf-native -o cat --no-pager |
    grep -E 'family tensors|boot growth|tp: rank|display carveout' | tail -10
cat /run/spark-attic/status.json
free -k -s 2 -c 5
```

On the head, run `python3 tools/bench.py --out ~/native-baseline.json` from the recipe root. Compare like-for-like runs with matching clocks, vision state, pool size and concurrency. Check for cached prompts. Keep a different output filename for each run and compare with `python3 tools/bench.py --compare ~/native-baseline.json ~/native-test.json`.

## Experimental whole-tensor placement

[Patch 0136](0136-dsv41-pack-kv-carveout.patch) targets TensorFold `83b5b7f186570f74066f31454b43f499d54a8628`. It is **outside** the automatic patch directory. The two measurements above used the existing allocator. The new Zig code still needs compilation and a two-Spark benchmark.

The patch checks the 256 subsets of the eight replicated tensors at allocation time. It keeps tensor indices, page tables, estimates and actual placement consistent. Split KV, populated spans, unsupported layouts and ties retain first fit. At the original 1,572,864-token pool it predicts four index tensors totaling 495.08 MiB in either a 510 or 512 MiB loan, saving about 57 MiB per rank. At 1,613,312 tokens the prediction is 507.81 MiB in either loan, close to the original regular memory cost. At 1,626,624 tokens it predicts 512 bytes left in a 512 MiB loan and about 18 MiB extra outside it. A 510 MiB loan cannot fit that last combination.

For a separate test build, run the following on one Spark from the fork root with Docker available. This uses the recipe's default builder and a separate temporary context. It does not touch the running installation or resync model data.

```bash
(
    set -eu
    ctx=$(mktemp -d)
    echo "Staged sources in $ctx"
    cp zig/Dockerfile "$ctx/"
    cp -R zig/patches-upstream "$ctx/"
    cp native/0136-dsv41-pack-kv-carveout.patch "$ctx/patches-upstream/"
    docker build --target builder -t tf-dsv41:kv-pack-test \
        --build-arg TF_REF=83b5b7f186570f74066f31454b43f499d54a8628 "$ctx"
    docker run --rm --workdir /tensorfold --entrypoint /opt/zig/zig \
        tf-dsv41:kv-pack-test build test-dsv41-kv
    docker run --rm --entrypoint tar tf-dsv41:kv-pack-test \
        -C /opt/tensorfold/bin -cf - tensorfold-dsv41 tf-dsv41 > "$ctx/ranks.tar"
    echo "Test binaries in $ctx/ranks.tar"
)
```

Only proceed if the build and tests pass. Keep backups of both original binaries. Stop serving on both machines and extract the same two test binaries into each `~/tensorfold-native/bin/`. Start both ranks without a pool override if the captured pool is stock. Check for `495 of the pool's 2685 MiB` and `4 of 8 family tensors` on both. Repeat the text and vision tests. Restore the saved binaries on both hosts to undo the experiment.

The launcher tests run locally with `python3 -m unittest discover -s native` from the fork root. They use synthetic plans and stub out systemd and the GPU.
