"""Install the pinned Task 2 runtime into a NEW directory (standard library only)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.runtime import check_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        parser.error('Destination already exists; choose a new directory. Existing checkouts are preserved.')
    lock = json.loads((ROOT / 'runtime.lock.json').read_text())
    patch = ROOT / 'patches/minicpm-task2.patch'
    if hashlib.sha256(patch.read_bytes()).hexdigest() != lock['patch_sha256']:
        raise ValueError('Patch checksum mismatch')
    subprocess.run(['git', 'clone', '--no-checkout', lock['repository'], str(destination)], check=True)
    subprocess.run(['git', '-C', str(destination), 'checkout', '--detach', lock['commit']], check=True)
    subprocess.run(['git', '-C', str(destination), 'apply', '--check', str(patch)], check=True)
    subprocess.run(['git', '-C', str(destination), 'apply', str(patch)], check=True)
    check_runtime(destination)
    print(f'Runtime source verified: {destination}.')


if __name__ == '__main__':
    main()
