"""Frozen, CPU-only development replay of the two native 7M Attention-TRMs."""
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time

import torch

from mechinterp.loopscope02.scripts import sudoku_prop, trm_sudoku as native

DEPTHS = (1, 2, 3, 4, 6, 8, 16)


def bank(seed, n):
    """Randomized independent completions, followed by uniquely solvable clue deletion."""
    rng = random.Random(seed)
    roots = []
    for _ in range(n):
        board = [0] * 81
        cells = list(range(81))
        rng.shuffle(cells)
        def fill():
            if all(board):
                return True
            options = sudoku_prop.candidate_mask(board)
            pos = min((p for p in cells if not board[p]), key=lambda p: sum(options[p]))
            digits = [i + 1 for i in range(9) if options[pos, i]]
            rng.shuffle(digits)
            for digit in digits:
                board[pos] = digit
                if fill():
                    return True
            board[pos] = 0
            return False
        if not fill():
            raise AssertionError('generation failed')
        answer = board.copy()
        rng.shuffle(cells)
        for pos in cells:
            value = board[pos]
            board[pos] = 0
            trial = board.copy()
            for _ in range(81):
                trial, forced, bad = sudoku_prop.step_propagation(trial)
                if bad or not forced or all(trial):
                    break
            if trial != answer or bad:
                board[pos] = value
            if board.count(0) == 42:
                break
        question = ''.join(str(x) if x else '.' for x in board)
        assert sudoku_prop.is_valid_solution(answer, board)
        roots.append((question, ''.join(map(str, answer))))
    return roots


def main(tag, path, out):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
    assert digest == native.TRM_CHECKPOINTS[tag]['sha256']
    model = native.PureSudokuTRM.from_state_dict(
        torch.load(path, map_location='cpu', weights_only=True), dtype=torch.float32)
    visits = []
    hooks = [b.register_forward_hook(lambda *_: visits.append(1)) for b in model.layers]
    report = {'model': tag, 'sha256': digest, 'qualification': [], 'development': [],
              'threshold': '>=4/8 exact R4', 'chance': 'uniform independent digits on the blanks: 9^(-blanks)',
              'dtype': 'float32', 'ncri': None, 'ncki': None}
    for phase, roots in [('qualification', bank(8104000, 8)), ('development', bank(8107000, 16))]:
        if phase == 'development' and not report['qualified']:
            break
        for question, answer in roots:
            with torch.inference_mode():
                emb = model.encode_inputs(native.encode_questions([question], 'cpu'))
                arms = ['dense'] if phase == 'qualification' else ['dense', 'reset', 'adaptive_valid']
                for arm in arms:
                    zh, zl = model.init_states(1)
                    visits.clear()
                    start = time.perf_counter()
                    for depth in range(1, (4 if phase == 'qualification' else 16) + 1):
                        if arm == 'reset' and depth > 1:
                            zh, zl = model.init_states(1)
                        zh, zl = model.act_step(zh, zl, emb)
                        pred = (model.digit_logits(zh).argmax(-1)[0] + 1).tolist()
                        text = ''.join(map(str, pred))
                        # Adaptive arm uses only public input clues and Sudoku validity.
                        stop = arm == 'adaptive_valid' and sudoku_prop.is_valid_solution(pred, sudoku_prop.parse_grid(question))
                        if (depth in DEPTHS or stop) and (phase != 'qualification' or depth == 4):
                            blocks = model.h_cycles * (model.l_cycles + 1) * len(model.layers)
                            assert len(visits) == blocks * depth
                            t, h = model.total_len, model.hidden_size
                            m = model.layers[0].down_proj.in_features
                            flops = len(visits) * (8*t*h*h + 6*t*h*m + 4*t*t*h)
                            report[phase].append(dict(root=question, target=answer, prediction=text,
                                arm=arm, depth=depth, visits=len(visits), correct=text == answer,
                                generated_tokens=0, core_matmul_flops=flops,
                                latency_ms=(time.perf_counter()-start)*1000,
                                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                stopped=stop or depth == 16))
                        if stop:
                            break
            (out/'capture.json').write_text(json.dumps(report))
        if phase == 'qualification':
            report['qualified'] = sum(r['correct'] for r in report[phase]) >= 4
    for hook in hooks:
        hook.remove()
    (out/'capture.json').write_text(json.dumps(report))
    print(tag, report['qualified'], len(report['development']))


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
