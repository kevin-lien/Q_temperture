"""Trusted local full checkpoints, committed only at complete episode boundaries."""
from pathlib import Path
import torch

from repro.config import file_hash
from repro.runtime import write_json
from repro.teacher import maybe_save_snapshot


def save_checkpoint(directory, state, final=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory/('final.pt' if final else 'latest.pt')
    temporary = directory/(target.name+'.tmp')
    torch.save(state, temporary)
    temporary.replace(target)
    maybe_save_snapshot(directory.parent, state)  # Small teacher files; never overwritten by later steps.
    index = {'path': str(target.resolve()), 'sha256': file_hash(target),
             'train_env_steps': state['train_env_steps'], 'final': final,
             'config_sha256': state['config_sha256'], 'implementation_sha256': state['implementation_sha256']}
    write_json(directory/'index.json', index)
    if final and (directory/'latest.pt').exists():
        (directory/'latest.pt').unlink()
    return index


def load_checkpoint(path):
    # These files contain NumPy/RNG/replay state and are only loaded from our own runs.
    return torch.load(Path(path), map_location='cpu')
