"""Validate Role 2 raw features and package a row-aligned NumPy tensor."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

FEATURE_NAMES = ['in_degree', 'out_degree', 'total_degree', 'undirected_degree',
                 'nbr_deg_mean', 'nbr_deg_max', 'two_hop_reach', 'triangles',
                 'clustering', 'component_size', 'pagerank']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(root, features_csv, output):
    root, features_csv, output = Path(root), Path(features_csv), Path(output)
    with (root / 'data/transaction_mapping.csv').open(newline='') as stream:
        mapping = list(csv.DictReader(stream))
    node_ids = np.array([int(row['node_id']) for row in mapping], dtype=np.int64)
    steps = np.array([int(row['time_step']) for row in mapping], dtype=np.int64)
    if not np.array_equal(node_ids, np.arange(len(mapping))):
        raise ValueError('Mapping must contain consecutive canonical IDs in order')
    values = np.empty((len(mapping), len(FEATURE_NAMES)), dtype=np.float64)
    count = 0
    with features_csv.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['node_id', 'time_step'] + FEATURE_NAMES:
            raise ValueError('Feature columns disagree with role2-v1')
        for i, row in enumerate(reader):
            if i >= len(mapping) or int(row['node_id']) != i or int(row['time_step']) != steps[i]:
                raise ValueError('Feature ID order, count, or time step disagrees with mapping')
            values[i] = [float(row[name]) for name in FEATURE_NAMES]
            count += 1
    if count != len(mapping) or not np.isfinite(values).all():
        raise ValueError('Missing rows or nonfinite features')
    output.parent.mkdir(parents=True, exist_ok=True)
    # Raw float64 preserves the CSV numerical values before model conversion.
    with output.open('wb') as stream:
        np.savez_compressed(stream, values=values, node_ids=node_ids,
                            time_steps=steps, feature_names=np.array(FEATURE_NAMES))
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True)
    manifest = dict(schema_version=1, feature_contract='role2-v1', shape=list(values.shape),
                    dtype=str(values.dtype), normalization='raw', feature_names=FEATURE_NAMES,
                    code_commit=commit.stdout.strip() if commit.returncode == 0 else None,
                    adapter_sha256=sha256(__file__),
                    tensor_sha256=sha256(output), feature_csv_sha256=sha256(features_csv),
                    input_sha256={name: sha256(root / 'data' / name)
                                  for name in ('transaction_mapping.csv', 'node_edges.csv')},
                    generation_command=f'python3 role4_GNN_Training/src/structural_features.py --root {root} --features-csv {features_csv} --output {output}')
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def manifest_path(tensor):
    tensor = Path(tensor)
    if tensor.suffix == '.npy':
        return tensor.with_suffix('.json')
    if tensor.suffix == '.npz':
        return tensor.with_suffix('.manifest.json')
    raise ValueError('Structural tensor must be .npy (Role 5) or .npz (Role 4)')


def load(root, tensor, steps):
    root, tensor = Path(root), Path(tensor)
    manifest = json.loads(manifest_path(tensor).read_text())
    if tensor.suffix == '.npy':
        if (manifest.get('adapter') != 'role5-adapter-v1'
                or manifest.get('feature_contract_version') != 'role2-v1'
                or manifest.get('columns') != FEATURE_NAMES
                or manifest.get('dtype') != 'float64'
                or manifest.get('normalized') is not False):
            raise ValueError('Invalid Role 5 feature contract, columns, dtype, or normalization')
        if manifest.get('npy_sha256') != sha256(tensor):
            raise ValueError('Role 5 tensor checksum mismatch')
        if manifest.get('mapping_sha256') != sha256(root / 'data/transaction_mapping.csv'):
            raise ValueError('Role 5 tensor uses a different canonical mapping')
        with (root / 'data/transaction_mapping.csv').open(newline='') as stream:
            mapping = list(csv.DictReader(stream))
        if ([int(row['node_id']) for row in mapping] != list(range(len(steps)))
                or not np.array_equal([int(row['time_step']) for row in mapping], steps)):
            raise ValueError('Role 5 mapping disagrees with trainer IDs or time steps')
        values = np.load(tensor, allow_pickle=False)
        if (values.shape != (len(steps), len(FEATURE_NAMES))
                or manifest.get('shape') != list(values.shape)
                or values.dtype != np.float64 or not np.isfinite(values).all()):
            raise ValueError('Invalid Role 5 tensor dimensions, dtype, or values')
        return values, manifest
    if manifest['tensor_sha256'] != sha256(tensor) or manifest['feature_contract'] != 'role2-v1':
        raise ValueError('Tensor checksum or feature contract mismatch')
    for name, expected in manifest['input_sha256'].items():
        if sha256(root / 'data' / name) != expected:
            raise ValueError(f'Tensor uses different input {name}')
    with np.load(tensor, allow_pickle=False) as data:
        values = data['values'].copy()
        if (values.shape != (len(steps), 11) or values.dtype != np.float64
                or data['feature_names'].tolist() != FEATURE_NAMES
                or manifest['feature_names'] != FEATURE_NAMES
                or not np.array_equal(data['node_ids'], np.arange(len(steps)))
                or not np.array_equal(data['time_steps'], steps)
                or not np.isfinite(values).all()):
            raise ValueError('Invalid structural tensor alignment, schema, or values')
    return values, manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--features-csv', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.features_csv, args.output), indent=2))
