"""Index branch-tip trees without materializing model files or protected task banks."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys

REPOS = ('LoopedTransformers', 'BPD', 'DataGoblin', 'HybridTRMLDT')
TARGETS = {
    'BPD-LOOP-RL/SLM': 'loop.reinforce|loop.rl.0|loop.slm|decoder.pilot',
    'AUX-V2-MMS-03': 'aux.gym.v2|aux.v2.mms',
    'LOOPSCOPE-02/Attention-TRM': 'loopscope.02|loopscope02|attention.trm',
    'BPD-RP-01–04': 'training.steering|bpd.rp.0?[1-4]',
    'CQ-05/06': 'cq.?0[56]|component.quotient',
    'DT04/05': 'dt0[45]|depth.steering.gym',
    'OLR-08B': 'olr.?08|online.loop',
    'LBF-19/20': 'lbf.?(19|20)|native.mms',
    'MOLT-09/12/13': 'molt.?(09|12|13)|molt.*(observer|retention|storage)',
    'DORY-04': 'dory.?04|dorygym',
    'HC-BPD': 'hc.bpd|hyper.connection',
    'Deuterium': 'deuterium',
    'Aleph': 'aleph.*(checkpoint|identity|recovery|ladder|placement)|aleph.next',
    'Baby Goblin': 'baby.goblin',
    'InkyNano': 'inky.?nano',
    'Inkling-2-Mini': 'inkling.?2|ink.bpd',
}
WEIGHT = re.compile(r'\.(pt|pth|ckpt|safetensors|gguf|onnx|npz|bin)$', re.I)


def index(repo):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True)
    refs = dict(line.split() for line in git(
        'for-each-ref', '--format=%(refname:strip=3) %(objectname)', 'refs/remotes/origin'
    ).splitlines() if not line.startswith('HEAD '))
    patterns = {name: re.compile(regex, re.I) for name, regex in TARGETS.items()}
    tree_cache = {}
    weights, sources = {}, defaultdict(dict)
    for rev in dict.fromkeys(refs.values()):
        tree = git('rev-parse', rev + '^{tree}').strip()
        if tree in tree_cache:
            continue
        tree_cache[tree] = rev
        for entry in git('ls-tree', '-r', tree).splitlines():
            meta, path = entry.split('\t', 1)
            oid = meta.split()[-1]
            # Store immutable locators once per observed path/blob identity.
            if WEIGHT.search(path):
                weights.setdefault((path, oid), rev)
            if not path.endswith(('.md', '.json', '.py', '.yaml', '.yml')):
                continue
            if any(word in path.lower() for word in ('/run/', '/raw/', '/vendor/', 'per_root', 'training_data/', '/benchmarks/raw', '/checkpoints/')):
                continue
            for name, pattern in patterns.items():
                if pattern.search(path):
                    sources[name].setdefault(path, rev)
    return {'refs': refs, 'unique_trees': len(tree_cache), 'weight_candidates': [
        {'path': p, 'blob': b, 'commit': c} for (p, b), c in sorted(weights.items())
    ], 'source_path_witnesses': sources}


def main():
    workspace, directory = map(Path, sys.argv[1:3])
    directory.mkdir(exist_ok=True, parents=True)
    for repo in REPOS:
        result = index(workspace / repo)
        artifacts = [json.loads(line) for line in (workspace/'audit'/f'{repo}.actions.jsonl').read_text().splitlines()]
        result['actions_listed'] = len(artifacts)
        result['actions_matches'] = [a for a in artifacts if any(
            re.search(regex, a['name'] + ' ' + str((a['workflow_run'] or {}).get('head_branch')), re.I)
            for regex in TARGETS.values()) or 'nocot' in a['name'].lower()]
        with gzip.open(directory / (repo + '.json.gz'), 'wt') as output:
            json.dump(result, output, sort_keys=True, separators=(',', ':'))
        print(repo, len(result['refs']), len(result['weight_candidates']), flush=True)


if __name__ == '__main__':
    main()
