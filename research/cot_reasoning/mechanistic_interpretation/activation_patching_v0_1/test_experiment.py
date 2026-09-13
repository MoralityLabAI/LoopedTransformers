import sys
import tempfile
from pathlib import Path
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import question, expected, patch_tensor, save, Runner, ROOT, PREVIOUS, read
from research.cot_reasoning.eval_to_skill.v0_1.skill_engine import Card, compile_skill
from research.cot_reasoning.eval_to_skill.v0_1.checkpoint_backend import exact_primitive
from research_gym.benchmarks.verified_reasoning_rollout_v0_6 import Cell


class PatchingTests(unittest.TestCase):
    def setUp(self):
        self.before = torch.arange(192, dtype=torch.float32).reshape(1, 6, 32) / 10
        self.donor = self.before + 0.7

    def test_sham_no_alias(self):
        result = patch_tensor(self.before, self.donor, 'sham', 1)
        self.assertTrue(torch.equal(result, self.before))
        self.assertNotEqual(result.data_ptr(), self.before.data_ptr())

    def test_full_replacement(self):
        self.assertTrue(torch.equal(patch_tensor(self.before, self.donor, 'full', 1), self.donor))

    def test_slot_isolation(self):
        for slot in range(6):
            result = patch_tensor(self.before, self.donor, f'slot_{slot}', 1)
            for other in range(6):
                target = self.donor if slot == other else self.before
                self.assertTrue(torch.equal(result[:, other], target[:, other]))

    def test_random_norm_and_reproducibility(self):
        for slot in range(6):
            a = patch_tensor(self.before, self.donor, f'random_{slot}', 123)
            b = patch_tensor(self.before, self.donor, f'random_{slot}', 123)
            self.assertTrue(torch.equal(a, b))
            self.assertAlmostEqual(float((a - self.before).norm()),
                                   float((self.donor[:, slot] - self.before[:, slot]).norm()), places=5)
            self.assertFalse(torch.equal(a, patch_tensor(self.before, self.donor, f'slot_{slot}', 123)))

    def test_zero_signal_random(self):
        result = patch_tensor(self.before, self.before, 'random_0', 1)
        self.assertTrue(torch.equal(result, self.before))

    def test_templates_with_independent_executor(self):
        reg = read(Path(__file__).parent / 'registration.json')
        cards = read(PREVIOUS / 'cards.json')
        skills = [compile_skill(Card.from_dict(c)) for c in cards]
        questions = set()
        for template in reg['templates']:
            answers = []
            for bit in (0, 1):
                q = question(template, bit)
                self.assertNotIn(q, questions)
                questions.add(q)
                result = skills[int(template.startswith('parity_'))].run(q, exact_primitive)
                self.assertEqual(result['answer'], 'true' if expected(template, bit) else 'false')
                self.assertGreaterEqual(len(result['trace']), 2)
                answers.append(result['answer'])
            self.assertNotEqual(*answers)

    def test_exclusive_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'receipt.json'
            save(path, {'a': 1})
            with self.assertRaises(FileExistsError): save(path, {'a': 2})

    def test_hooks_and_full_control_on_untrained_fixture(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        old_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            model = Cell({'d_model': 32, 'nhead': 4, 'dim_feedforward': 64, 'dropout': 0, 'layers': 1}, 'typed_cell').eval()
            skill = compile_skill(Card.from_dict(read(PREVIOUS / 'cards.json')[0]))
            runner = Runner(model, float('inf'))
            clean, captures, _ = runner.run(skill, question('double_not', 0))
            for site in runner.sites:
                result, _, _ = runner.run(skill, question('double_not', 1), site=site,
                                          arm='full', donor=captures[0][site])
                self.assertTrue(torch.allclose(torch.tensor(clean['logits'][0]), torch.tensor(result['logits'][0])))
                self.assertTrue(all(not m._forward_hooks for m in runner.sites.values()))
            with self.assertRaises(ValueError):
                runner.run(skill, question('double_not', 0), site='post_attention', arm='invalid_0', donor=captures[0]['post_attention'])
            self.assertTrue(all(not m._forward_hooks for m in runner.sites.values()))
        finally:
            torch.backends.mha.set_fastpath_enabled(old_fastpath)


if __name__ == '__main__': unittest.main()
