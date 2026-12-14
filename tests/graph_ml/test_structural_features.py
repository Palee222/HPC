"""Regression checks for the Role 4/5 tensor boundary. No GPU required."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/graph_ml'))
from structural_features import FEATURE_NAMES, load, prepare, sha256


class TensorHandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'data').mkdir()
        self.mapping = self.root / 'data/transaction_mapping.csv'
        self.mapping.write_text('transaction_id,node_id,time_step\na,0,1\nb,1,2\n')
        (self.root / 'data/node_edges.csv').write_text('source_node,target_node\n')
        self.tensor = self.root / 'features.npy'
        self.values = np.arange(22, dtype=np.float64).reshape(2, 11)
        np.save(self.tensor, self.values)
        self.info = dict(adapter='role5-adapter-v1', feature_contract_version='role2-v1',
                         columns=FEATURE_NAMES, shape=[2, 11], dtype='float64', normalized=False,
                         npy_sha256=sha256(self.tensor), mapping_sha256=sha256(self.mapping))
        self.write_info()

    def write_info(self):
        self.tensor.with_suffix('.json').write_text(json.dumps(self.info))

    def test_role5_round_trip(self):
        values, info = load(self.root, self.tensor, np.array([1, 2]))
        np.testing.assert_array_equal(values, self.values)
        self.assertEqual(info, self.info)

    def test_changed_mapping_rejected(self):
        self.mapping.write_text(self.mapping.read_text().replace('a,0', 'different,0'))
        with self.assertRaisesRegex(ValueError, 'different canonical mapping'):
            load(self.root, self.tensor, [1, 2])

    def test_sidecar_contract_rejected(self):
        for field, value in [('columns', list(reversed(FEATURE_NAMES))), ('normalized', True),
                             ('dtype', 'float32'), ('feature_contract_version', 'unknown'),
                             ('adapter', 'unknown'), ('shape', [2, 12])]:
            with self.subTest(field=field):
                original = self.info[field]
                self.info[field] = value
                self.write_info()
                with self.assertRaises(ValueError):
                    load(self.root, self.tensor, [1, 2])
                self.info[field] = original

    def test_tampered_tensor_rejected(self):
        self.tensor.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load(self.root, self.tensor, [1, 2])

    def test_wrong_trainer_steps_rejected(self):
        with self.assertRaisesRegex(ValueError, 'time steps'):
            load(self.root, self.tensor, [2, 1])

    def test_invalid_array_rejected(self):
        arrays = [self.values.astype(np.float32), self.values[:1],
                  np.full((2, 11), np.nan), np.full((2, 11), np.inf)]
        for values in arrays:
            with self.subTest(shape=values.shape, dtype=str(values.dtype)):
                np.save(self.tensor, values)
                self.info['npy_sha256'] = sha256(self.tensor)
                self.write_info()
                with self.assertRaisesRegex(ValueError, 'dimensions, dtype, or values'):
                    load(self.root, self.tensor, [1, 2])

    def test_role4_npz_still_supported(self):
        features = self.root / 'features.csv'
        with features.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['node_id', 'time_step'] + FEATURE_NAMES)
            for i, row in enumerate(self.values):
                writer.writerow([i, i + 1] + row.tolist())
        output = self.root / 'structural.npz'
        prepare(self.root, features, output)
        values, _ = load(self.root, output, [1, 2])
        np.testing.assert_array_equal(values, self.values)


if __name__ == '__main__':
    unittest.main()
