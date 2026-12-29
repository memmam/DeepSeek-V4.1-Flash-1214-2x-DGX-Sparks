#!/usr/bin/env python3
"""Replace private spark-native.py copies from this checkout, keeping each HOSTS map."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

# Each host keeps its own pins. Only the public launcher travels over SSH.
INSTALL = r'''
import ast, re, sys, tempfile
from pathlib import Path

path = Path.home() / "spark-native.py"
old = path.read_bytes()
data = sys.stdin.buffer.read()
pattern = rb"(?m)^HOSTS\s*=\s*\{[^}]*\}"
matches = re.findall(pattern, old)
if len(matches) != 1:
    sys.exit("Expected one literal HOSTS mapping in the existing launcher.")
mapping = matches[0]
if not isinstance(ast.literal_eval(mapping.split(b"=", 1)[1].decode().strip()), dict):
    sys.exit("Check your existing HOSTS mapping.")
new, count = re.subn(pattern, lambda _: mapping, data)
if count != 1 or b'"--peers"' not in new or path.is_symlink():
    sys.exit("Check the launcher files.")
compile(new, str(path), "exec")
if re.search(rb"(?m)^CONTROL\s*=.*spark-native-ctl", old):
    print("Keeping locally configured passwordless launcher:", path)
    new = old
elif path.with_name("spark-native.py.before-sudo").exists():
    sys.exit("Unpatched launcher with a passwordless setup backup. "
             "Run spark-sudo-setup.py interactively on this host before updating.")
if new != old:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".spark-native-", delete=False) as f:
        f.write(new)
    tmp = Path(f.name)
    try:
        tmp.chmod(0o700)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".spark-native-",
                                         suffix=".previous", delete=False) as backup:
            backup.write(old)
        print("Previous launcher saved as", backup.name)
        if path.read_bytes() != old or path.is_symlink():
            sys.exit("Launcher changed during update. Check the existing copy.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
print("Ready", path)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", nargs="+", help="SSH destinations, excluding this host")
    args = parser.parse_args()
    source = Path(__file__).with_name("spark-native.py").read_bytes()
    compile(source, "spark-native.py", "exec")
    cmd = ["python3", "-I", "-c", INSTALL]
    for target in args.workers:
        print(f"Updating {target}...", flush=True)
        subprocess.run(["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10", "--",
                        target, shlex.join(cmd)], input=source, check=True)
    print("Updating the head...", flush=True)
    subprocess.run(cmd, input=source, check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as err:
        sys.exit(f"Update stopped (exit {err.returncode}). Check each host before starting.")
    except (OSError, SyntaxError) as err:
        sys.exit(f"Update stopped. Check each host before starting. {err}")

