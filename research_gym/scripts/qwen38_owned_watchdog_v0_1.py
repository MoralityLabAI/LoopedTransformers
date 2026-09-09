"""Adopt one confirmed allocation, no create permission/path, explicit API timeouts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from qwen38_pod_controller_v0_1 import owned, safe, write, unwrap, TERMINAL

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['start', 'watch'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--id', required=True)
    a = ap.parse_args()
    run = Path(a.run)
    state = json.loads((run / 'state.json').read_text())
    cfg = json.loads((run / 'config.json').read_text())
    from prime_cli.client import APIClient
    c = APIClient()
    def get():
        p = unwrap(c.request('GET', '/pods/' + a.id, timeout=15))
        if not owned(p, state['name'], cfg['safety']['other_pods_must_not_be_modified'], a.id):
            raise RuntimeError('Exact ownership check failed')
        return p
    if a.mode == 'start':
        p = get()
        write(run / 'adoption.json', {'pod': safe(p), 'deadline_epoch': state['deadline_epoch'], 'reason': 'Prime APIClient.request timeout=None disables client timeout; adopt confirmed ID without another allocation'})
        with (run / 'watchdog.log').open('ab') as log:
            proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), 'watch', '--run', str(run), '--id', a.id], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        print(json.dumps({'watchdog_pid': proc.pid, 'id': a.id, 'deadline_epoch': state['deadline_epoch']}))
        return
    deadline = state['deadline_epoch'] - cfg['budget']['shutdown_grace_seconds']
    while time.time() < deadline and not (run / 'STOP').exists():
        try:
            p = get()
            write(run / 'watchdog_status.json', {'pid': os.getpid(), 'pod': safe(p), 'deadline_epoch': state['deadline_epoch'], 'checked_epoch': time.time()})
            if str(p.get('status')).upper() in TERMINAL:
                write(run / 'termination_verified.json', {'pod': safe(p), 'time': time.time()})
                return
        except Exception as exc:
            write(run / 'watchdog_check_error.json', {'error_type': type(exc).__name__, 'time': time.time()})
        time.sleep(15)
    for attempt in range(30):
        try:
            p = get()
            if str(p.get('status')).upper() in TERMINAL:
                write(run / 'termination_verified.json', {'pod': safe(p), 'time': time.time()})
                return
            c.request('DELETE', '/pods/' + a.id, timeout=15)
            write(run / 'termination_requested.json', {'id': a.id, 'name': state['name'], 'time': time.time()})
        except Exception as exc:
            write(run / 'cleanup_attention.json', {'attempt': attempt + 1, 'error_type': type(exc).__name__, 'id': a.id, 'time': time.time()})
        time.sleep(10)

if __name__ == '__main__':
    main()
