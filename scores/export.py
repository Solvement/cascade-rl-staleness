"""Export aligned score arrays without text, original IDs, dates or checkpoint parameters."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


SEEDS = (101, 202, 303)
ARMS = ('base', 'a', 'b', 'plain', 'slow', 'edge', 'generic', 'scramble',
        'gain', 'uniform', 'kl', 'cross', 'random', 'gainproj', 'shield',
        'binary', 'line', 'cap', 'squash', 'flat', 'oracle', 'randomcap', 'hard')
GATES = ('line', 'binary', 'hard', 'shield')


def from_records(records, truth):
    """Convert a dictionary keyed by (arm, seed) and local answer key to arrays.

    Only the anonymous ordinal position within each task links a case across seeds.
    Input records are dictionaries containing logits and, where needed, a gate
    coefficient per view. The frozen base only requires seed 101.
    """
    tasks = [sorted(k for k, row in truth.items() if row['task'] == task)
             for task in ('a', 'b')]
    if len(truth) != 1600 or list(map(len, tasks)) != [800, 800]:
        raise ValueError('Expected two panels of 800 test cases')
    order = tasks[0] + tasks[1]
    labels = [truth[k]['y'] for k in order]
    if any(not isinstance(v, (int, np.integer)) or not 0 <= v < 4 for v in labels):
        raise ValueError('Invalid action in answer key')
    result = {'y': np.asarray(labels, dtype=np.int8)}
    for name in ARMS:
        for key in ('logits', 'gate') if name in GATES else ('logits',):
            stack = []
            for seed in SEEDS:
                values = records[name, 101 if name == 'base' else seed][key]
                if set(values) != set(order):
                    raise ValueError(f'Unexpected cases in {name} {key}')
                stack.append([values[k] for k in order])
            array = np.asarray(stack, dtype=np.float32)
            expected = (3, 1600, 2, 4) if key == 'logits' else (3, 1600, 2)
            if array.shape != expected or not np.isfinite(array).all():
                raise ValueError(f'Invalid {name} {key} tensor')
            result[name if key == 'logits' else 'gate_' + name] = array
    return result


def from_zip(archive, key):
    """Read only the GPU worker's score JSONs. Skip the state dictionaries."""
    records = {}
    with ZipFile(archive) as source:
        for file in source.namelist():
            if not (file.startswith('scores/') and file.endswith('.json')):
                continue
            row = json.loads(source.read(file))
            pair = row['stage'], row['seed']
            if pair in records:
                raise ValueError(f'Duplicate arm/seed {pair}')
            records[pair] = row
    return from_records(records, json.loads(Path(key).read_bytes()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('key', type=Path)
    cli.add_argument('destination', type=Path)
    paths = cli.parse_args()
    np.savez_compressed(paths.destination, **from_zip(paths.archive, paths.key))
