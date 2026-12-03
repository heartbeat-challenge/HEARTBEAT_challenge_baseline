"""Dependency checks that run before importing CUDA/model libraries."""
import argparse
import hashlib
import json
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / 'runtime.lock.json'


def check_runtime(repo, adapter=None):
    if not repo:
        raise ValueError('Set --duplex-repo; see README runtime installation.')
    repo = Path(repo).resolve()
    lock = json.loads(LOCK.read_text())
    for name, expected in lock['files'].items():
        path = repo / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Incompatible duplex runtime: {path}. Run scripts/setup_runtime.py as documented.')
    if adapter:
        adapter = Path(adapter)
        for name in ('adapter_config.json', 'adapter_model.safetensors'):
            if not (adapter / name).is_file():
                raise ValueError(f'Missing adapter file: {adapter / name}')
        config = json.loads((adapter / 'adapter_config.json').read_text())
        if config.get('peft_type') != 'LORA' or config.get('use_dora') or config.get('use_rslora'):
            raise ValueError('This runtime supports standard PEFT LoRA only (no DoRA/rsLoRA).')
    return lock


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duplex-repo', required=True)
    parser.add_argument('--adapter')
    args = parser.parse_args()
    print(json.dumps(check_runtime(args.duplex_repo, args.adapter), indent=2))
