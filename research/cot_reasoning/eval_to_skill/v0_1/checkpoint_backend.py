"""Read-only, hash-checked adapter for already-trained finite semantic cells."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def exact_primitive(op, a, b):
    if op == 'not': return 1 - a
    if op == 'and': return int(a == 1 and b == 1)
    if op == 'or': return int(a == 1 or b == 1)
    if op == 'xor': return int(a != b)
    raise ValueError('Unknown primitive')

def load_backend(arm, registration):
    if arm == 'exact':
        return exact_primitive, {'kind': 'exact', 'parameters': 0}
    import torch
    from research_gym.benchmarks.verified_reasoning_rollout_v0_6 import Cell, State, Instruction
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pred = registration['predecessor']
    for field in ('config', 'source'):
        if sha(ROOT / pred[field]) != pred[field + '_sha256']:
            raise ValueError('Predecessor drift: ' + field)
    policy, seed_text = arm.rsplit('_seed', 1)
    seed = int(seed_text)
    base = ROOT / pred['checkpoints']
    receipt = json.loads((base / (arm + '.json')).read_text())
    path = base / (arm + '.pt')
    if sha(path) != receipt['checkpoint_sha256']:
        raise ValueError('Checkpoint drift')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    for field, value in [('policy', policy), ('seed', seed), ('config_sha256', pred['config_sha256']), ('source_sha256', pred['source_sha256'])]:
        if checkpoint[field] != value or receipt[field] != value:
            raise ValueError('Checkpoint lineage mismatch: ' + field)
    config = json.loads((ROOT / pred['config']).read_text())
    model = Cell(config['model'], policy)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    def predict(op, left, right):
        if op == 'not':
            state, instruction = State(left, 0, 0), Instruction(7, 0, 0)
        else:
            state = State(left, right, {'and': 0, 'or': 1, 'xor': 2}[op])
            instruction = Instruction(3, 0, 0)
        return model.predict([(state, instruction)])[0]
    return predict, {'kind': policy, 'seed': seed, 'parameters': sum(p.numel() for p in model.parameters()),
                     'checkpoint_sha256': sha(path), 'torch_version': torch.__version__}
