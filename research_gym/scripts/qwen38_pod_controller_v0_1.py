"""One allocation, exact-owner cleanup, detached two-hour watchdog (WSL)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/specialist_qwen38_pod_v0_1.json'
TERMINAL = {'TERMINATED', 'DELETED', 'STOPPED'}

class BoundedClient:
    """Prime request(timeout=None) disables httpx's default: always override it."""
    def __init__(self, client):
        self.client = client
    def request(self, method, endpoint, **kwargs):
        return self.client.request(method, endpoint, timeout=15, **kwargs)
    def get(self, endpoint):
        return self.request('GET', endpoint)
    def delete(self, endpoint):
        return self.request('DELETE', endpoint)

def remaining(state, now=None):
    # A missing monotonic deadline must fail closed, never silently gain time.
    return state['deadline_monotonic'] - (time.monotonic() if now is None else now)

def write(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)

def unwrap(data):
    return data.get('data', data)

def safe(p):
    return {k: p.get(k) for k in ('id', 'name', 'status', 'gpuName', 'priceHr', 'sshConnection', 'installationProgress')}

def owned(p, name, excluded, expected=None):
    ident = p.get('id')
    return bool(ident and p.get('name') == name and ident not in excluded and (expected is None or ident == expected))

def discover(client, name, excluded):
    rows = unwrap(client.get('/pods'))
    if isinstance(rows, dict):
        rows = rows.get('pods', [])
    matches = [p for p in rows if owned(p, name, excluded)]
    if len(matches) > 1:
        raise RuntimeError('Multiple exact-name pods; manual reconciliation required')
    return matches[0] if matches else None

def cleanup(client, run, name, excluded, ident):
    p = unwrap(client.get('/pods/' + ident))
    if not owned(p, name, excluded, ident):
        raise RuntimeError('Cleanup ownership mismatch: refusing deletion')
    if str(p.get('status')).upper() not in TERMINAL:
        client.delete('/pods/' + ident)
    write(run / 'termination_requested.json', {'id': ident, 'name': name, 'time': time.time()})
    return ident

def daemon(run):
    from prime_cli.client import APIClient
    client = BoundedClient(APIClient())
    cfg = json.loads((run / 'config.json').read_text())
    state = json.loads((run / 'state.json').read_text())
    name, deadline = state['name'], state['deadline_epoch']
    excluded = cfg['safety']['other_pods_must_not_be_modified']
    ident = None
    def stop(*_):
        (run / 'STOP').touch()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        if remaining(state) <= 0:
            raise RuntimeError('Deadline elapsed before allocation')
        # Intent is durable before POST. Never retry a potentially successful POST.
        payload = {'pod': dict(cfg['pod'], name=name), 'provider': cfg['provider'], 'disks': []}
        write(run / 'create_intent.json', payload)
        try:
            created = unwrap(client.request('POST', '/pods', json=payload))
            if owned(created, name, excluded):
                ident = created['id']
                state['pod'] = safe(created)
        except Exception as exc:
            state['create_error_type'] = type(exc).__name__
        for _ in range(12):
            if ident:
                break
            found = discover(client, name, excluded)
            if found:
                ident = found['id']
                state['pod'] = safe(found)
                break
            time.sleep(10)
        if not ident:
            raise RuntimeError('Allocation not found after one POST; no automatic retry')
        state.update(id=ident, controller_pid=os.getpid(), phase='monitoring')
        write(run / 'state.json', state)
        while remaining(state) > cfg['budget']['shutdown_grace_seconds'] and not (run / 'STOP').exists():
            p = unwrap(client.get('/pods/' + ident))
            if not owned(p, name, excluded, ident):
                raise RuntimeError('Live ownership mismatch')
            state.update(pod=safe(p), checked_epoch=time.time())
            write(run / 'state.json', state)
            if str(p.get('status')).upper() in TERMINAL:
                break
            time.sleep(15)
    except Exception as exc:
        state.update(phase='failed', error_type=type(exc).__name__)
        write(run / 'state.json', state)
    finally:
        # Reconcile uncertain POST by exact unique name before cleanup, never reallocate.
        for attempt in range(12):
            try:
                if not ident:
                    found = discover(client, name, excluded)
                    ident = found['id'] if found else None
                if ident:
                    cleanup(client, run, name, excluded, ident)
                    for _ in range(12):
                        p = unwrap(client.get('/pods/' + ident))
                        if not owned(p, name, excluded, ident):
                            raise RuntimeError('Termination verification ownership mismatch')
                        if str(p.get('status')).upper() in TERMINAL:
                            write(run / 'termination_verified.json', {'pod': safe(p), 'time': time.time()})
                            state.update(phase='terminated', pod=safe(p))
                            write(run / 'state.json', state)
                            return
                        time.sleep(10)
                    raise RuntimeError('Termination not yet confirmed')
                write(run / 'no_allocation_found.json', {'name': name, 'time': time.time()})
                return
            except Exception as exc:
                write(run / 'cleanup_attention.json', {'attempt': attempt + 1, 'error_type': type(exc).__name__, 'id': ident, 'name': name})
                time.sleep(10)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['start', 'daemon'])
    parser.add_argument('--run')
    args = parser.parse_args()
    if args.mode == 'daemon':
        daemon(Path(args.run))
        return
    cfg = json.loads(CONFIG.read_text())
    if cfg['budget']['allocation_attempts'] != 1 or cfg['budget']['max_lifetime_seconds'] > 7200:
        raise ValueError('Deployment exceeds registered bounds')
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    run = ROOT / 'experiments/specialist_qwen38_pod_v0_1' / stamp
    run.mkdir(parents=True, exist_ok=False)
    write(run / 'config.json', cfg)
    state = {'name': 'qwen38-specialist-' + stamp, 'started_epoch': time.time(), 'deadline_epoch': time.time() + cfg['budget']['max_lifetime_seconds'], 'phase': 'starting', 'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(run / 'state.json', state)
    state['deadline_monotonic'] = time.monotonic() + cfg['budget']['max_lifetime_seconds']
    write(run / 'state.json', state)
    with (run / 'controller.log').open('ab') as log:
        proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), 'daemon', '--run', str(run)], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    print(json.dumps({'run': str(run), 'pid': proc.pid, 'deadline_epoch': state['deadline_epoch']}))

if __name__ == '__main__':
    main()
