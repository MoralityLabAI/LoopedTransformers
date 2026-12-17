"""Atomic, single-writer cell journal for long cache-free campaigns (Linux/WSL)."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    fd, tmp = tempfile.mkstemp(prefix='.partial-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def key(row):
    return row['root'], row['depth'], row['arm'], row['beta']


class Journal:
    def __init__(self, directory, manifest, resume=False):
        self.directory = Path(directory)
        self.manifest = manifest
        self.raw = encoded(manifest)
        self.hash = sha(self.raw)
        self.resume = resume
        self.plan = [(r['root_id'], d, mode, beta) for r in manifest['roots']
                     for d in manifest['depths'] for mode, beta in
                     (manifest['arms'] if d > 3 else manifest['arms'][:1])]
        if len(set(self.plan)) != len(self.plan): raise ValueError('duplicate planned cell')
        self.index = {k: i for i,k in enumerate(self.plan)}
        self.rows = {}

    @contextmanager
    def open(self):
        import fcntl
        if self.resume:
            if not self.directory.is_dir(): raise ValueError('resume directory missing')
        else: self.directory.mkdir(parents=True, exist_ok=False)
        with (self.directory / '.lock').open('a+b') as lock:
            try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc: raise RuntimeError('another writer holds campaign lock') from exc
            mp = self.directory / 'manifest.json'; cells = self.directory / 'cells'
            if self.resume:
                if mp.read_bytes() != self.raw: raise ValueError('resume manifest mismatch')
                if not cells.is_dir(): raise ValueError('resume cell directory missing')
            else:
                atomic(mp, self.raw); cells.mkdir()
            for path in sorted(cells.glob('*.json')):
                envelope = json.loads(path.read_bytes()); row = envelope['record']; k = key(row)
                if (envelope['manifest_sha256'] != self.hash or envelope['record_sha256'] != sha(encoded(row))
                    or k not in self.index or path.name != f'{self.index[k]:06d}.json' or k in self.rows):
                    raise ValueError('invalid journal cell '+path.name)
                self.rows[k] = row
            for k in self.rows:
                if k[2] != 'plain' and (k[0],k[1],*self.manifest['arms'][0]) not in self.rows:
                    raise ValueError('missing paired baseline cell')
            cp=self.directory/'complete.json'
            if cp.exists():
                record_file=self.directory/'records.jsonl'
                expected=b''.join(encoded(self.rows[k]) for k in self.plan if k in self.rows)
                c=json.loads(cp.read_bytes())
                if (len(self.rows)!=len(self.plan) or record_file.read_bytes()!=expected
                    or c != {'n':len(self.plan),'records_sha256':sha(expected)}):
                    raise ValueError('invalid completed campaign')
            yield self

    def put(self, row):
        k=key(row)
        if k not in self.index or k in self.rows: raise ValueError('unexpected or duplicate cell')
        if k[2]!='plain' and (k[0],k[1],*self.manifest['arms'][0]) not in self.rows:
            raise ValueError('missing paired baseline')
        e={'manifest_sha256':self.hash,'record_sha256':sha(encoded(row)),'record':row}
        atomic(self.directory/'cells'/f'{self.index[k]:06d}.json',encoded(e))
        self.rows[k]=row

    def parity(self, result):
        p=self.directory/'parity.json'
        if p.exists() and p.read_bytes()!=encoded(result): raise ValueError('resume R3 parity changed')
        if not p.exists(): atomic(p,encoded(result))

    def finish(self):
        if set(self.rows)!=set(self.plan): raise ValueError('incomplete campaign')
        raw=b''.join(encoded(self.rows[k]) for k in self.plan)
        atomic(self.directory/'records.jsonl',raw)
        atomic(self.directory/'complete.json',encoded({'n':len(self.plan),'records_sha256':sha(raw)}))
