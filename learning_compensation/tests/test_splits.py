import json
import tempfile
import unittest
from pathlib import Path
from learning_compensation.data.split import split


class Splits(unittest.TestCase):
    def test_repeated_routes_stay_together_and_holdout_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for group in ('route_a', 'route_b', 'unseen_speed'):
                for repeat in range(2):
                    trajectory = group + '_' + str(repeat)
                    directory = root / trajectory
                    directory.mkdir()
                    # Split only hashes files and metadata, never reads features.
                    (directory / 'windows.npz').write_bytes(b'labels')
                    (directory / 'x.npy').write_bytes(b'windows')
                    (directory / 'manifest.json').write_text(json.dumps({
                        'metadata': {'trajectory_id': trajectory, 'group_id': group}}))
            output = root / 'split.json'
            split(root, output, seed=7, held_out_groups=['unseen_speed'])
            result = json.loads(output.read_text())['splits']
            self.assertEqual({e['group_id'] for e in result['test']}, {'unseen_speed'})
            group_sets = [{e['group_id'] for e in result[name]} for name in ('train', 'validation', 'test')]
            self.assertFalse(group_sets[0] & group_sets[1])
            self.assertFalse(group_sets[0] & group_sets[2])
            self.assertFalse(group_sets[1] & group_sets[2])
            self.assertTrue(all(len(result[name]) == 2 for name in result))


if __name__ == '__main__':
    unittest.main()
