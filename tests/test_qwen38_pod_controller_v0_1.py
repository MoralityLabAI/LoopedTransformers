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
    def test_wall_clock_is_not_deadline_clock(self):
        state = {'deadline_epoch': -1000000, 'deadline_monotonic': 120}
        self.assertEqual(c.remaining(state, now=100), 20)
        self.assertEqual(c.remaining(state, now=130), -10)
        with self.assertRaises(KeyError):
            c.remaining({'deadline_epoch': 99999999999}, now=0)
    def test_every_http_method_has_explicit_timeout(self):
        class Capture:
            def __init__(self):
                self.calls = []
            def request(self, *args, **kwargs):
                self.calls.append((args, kwargs))
        raw = Capture()
        client = c.BoundedClient(raw)
        client.get('/pods')
        client.request('POST', '/pods', json={'pod': {}})
        client.delete('/pods/new')
        self.assertEqual(len(raw.calls), 3)
        self.assertTrue(all(kwargs['timeout'] == 15 for _, kwargs in raw.calls))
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
