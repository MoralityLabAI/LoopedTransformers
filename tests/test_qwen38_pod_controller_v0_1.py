import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('controller', Path(__file__).resolve().parents[1] / 'research_gym/scripts/qwen38_pod_controller_v0_1.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

class Fake:
    def __init__(self, pod):
        self.pod, self.deleted = pod, []
    def get(self, path):
        return {'data': [self.pod] if path == '/pods' else self.pod}
    def delete(self, path):
        self.deleted.append(path)

class OwnershipTests(unittest.TestCase):
    def test_exact_owner_only(self):
        p = {'id': 'new', 'name': 'ours', 'status': 'ACTIVE'}
        self.assertTrue(c.owned(p, 'ours', ['other'], 'new'))
        self.assertFalse(c.owned(p, 'ours', ['new']))
        self.assertFalse(c.owned(p, 'theirs', []))
        self.assertFalse(c.owned(p, 'ours', [], 'other'))
    def test_reconcile_without_create(self):
        f = Fake({'id': 'new', 'name': 'ours'})
        self.assertEqual(c.discover(f, 'ours', [])['id'], 'new')
        self.assertIsNone(c.discover(f, 'theirs', []))
    def test_cleanup_rejects_wrong_name(self):
        f = Fake({'id': 'new', 'name': 'theirs', 'status': 'ACTIVE'})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                c.cleanup(f, Path(tmp), 'ours', [], 'new')
        self.assertEqual(f.deleted, [])
    def test_cleanup_exact_id(self):
        f = Fake({'id': 'new', 'name': 'ours', 'status': 'ACTIVE'})
        with tempfile.TemporaryDirectory() as tmp:
            c.cleanup(f, Path(tmp), 'ours', [], 'new')
        self.assertEqual(f.deleted, ['/pods/new'])
    def test_terminal_no_delete(self):
        f = Fake({'id': 'new', 'name': 'ours', 'status': 'TERMINATED'})
        with tempfile.TemporaryDirectory() as tmp:
            c.cleanup(f, Path(tmp), 'ours', [], 'new')
        self.assertEqual(f.deleted, [])

if __name__ == '__main__':
    unittest.main()
