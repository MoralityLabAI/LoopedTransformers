"""Small, nontrivial upstream-model checks for the BC01 CPU adapter.

Run without downloading weights:
    python test_basil_cpu.py --upstream /path/to/basil

The fixture retains all fourteen physical blocks and four recurrent visits.
Nonzero random adaLN gates and an output head exercise actual computation.
"""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

import torch

from basil_cpu import BasilCPU, _load_source


UPSTREAM = Path(__file__).resolve().parents[3] / "basil-upstream"


class TinyBasilTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source = _load_source(UPSTREAM)
        torch.set_num_threads(2)
        cfg = source.BasilConfig(
            vocab_size=64, dim=32, n_heads=4, cond_dim=8, block_size=4
        )
        m = BasilCPU.__new__(BasilCPU)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(907)
            m.model = source.BasilModel(cfg).eval()
            m.bb = m.model.backbone
            m.backbone = m.bb
            m.cfg = cfg
            m.config = cfg
            m.block_size = cfg.block_size
            m.vocab_size = cfg.vocab_size
            m.pad_id = cfg.pad_token_id
            with torch.no_grad():
                m.bb.output.weight.normal_(0, 0.1)
                m.bb.norm.adaLN_modulation.weight.normal_(0, 0.1)
                m.bb.norm.adaLN_modulation.bias.normal_(0, 0.1)
                for block in m.bb.layers.values():
                    block.adaLN_modulation.weight.normal_(0, 0.1)
                    block.adaLN_modulation.bias.normal_(0, 0.1)
        m.model.requires_grad_(False)
        cls.m = m
        cls.cache = m.prefill([1, 2, 3, 4], seed=8)
        cls.xt = torch.tensor([[31, 21, 11, 1]])
        cls.trace = m.trace(cls.xt, cls.cache, alpha=0.2, seed=9)

    def test_upstream_and_replay_are_bitwise_equal(self) -> None:
        report = self.m.upstream_trace_parity(
            self.xt, self.cache, alpha=0.2, seed=9
        )
        for name, value in report.items():
            if name.endswith("equal"):
                self.assertTrue(value, name)
            else:
                self.assertEqual(value, 0.0, name)
        self.assertEqual(len(self.cache.slots), 29)
        self.assertEqual(len(self.trace.states), 8)
        self.assertFalse(torch.equal(self.trace.states[0], self.trace.states[7]))

    def test_seeded_calls_preserve_rng_and_reproduce_states(self) -> None:
        before = torch.random.get_rng_state().clone()
        cache = self.m.prefill([1, 2, 3, 4], seed=8)
        repeated = self.m.trace(self.xt, cache, alpha=0.2, seed=9)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for first, second in zip(self.trace.states, repeated.states):
            self.assertTrue(torch.equal(first, second))

    def test_patch_delivery_and_identity_controls(self) -> None:
        for stage in (0, 3, 5):
            own = self.trace.states[stage]
            identity = self.m.resume(self.trace, stage=stage, donor=own)
            self.assertTrue(torch.equal(identity, self.trace.latent))
            empty_tail = self.m.resume(self.trace, stage=stage, coda_layers=[])
            self.assertTrue(torch.equal(empty_tail, own))
        donor = self.trace.states[3].clone()
        donor[:, 0, 0] += 1
        patched = self.m.resume(self.trace, stage=3, donor=donor)
        self.assertFalse(torch.equal(patched, self.trace.latent))
        self.assertFalse(torch.equal(
            self.m.logits(patched, self.trace.cond), self.m.readout(self.trace)
        ))
        zero_strength = self.m.resume(
            self.trace, stage=3, donor=donor, strength=0.0
        )
        self.assertTrue(torch.equal(zero_strength, self.trace.latent))

    def test_readout_shapes_and_invalid_schedules(self) -> None:
        self.assertEqual(tuple(self.m.readout(self.trace, stage=3).shape), (1, 1, 64))
        self.assertEqual(tuple(self.m.readout(self.trace, positions=None).shape), (1, 4, 64))
        with self.assertRaises(ValueError):
            self.m.trace(self.xt, self.cache, alpha=0.2, seed=9, loops=3)
        with self.assertRaises(ValueError):
            self.m.resume(self.trace, stage=3, coda_layers=[7])
        with self.assertRaises(ValueError):
            self.m.resume(self.trace, coda_layers=[13, 12])

    def test_answer_prefix_precedes_block_padding(self) -> None:
        # These known token runs isolate template ordering from BPE behavior.
        class TokenizerFixture:
            def prompt_ids(self, prompt):
                return [10, 11, 12]

            def no_think_prefill(self):
                return [20, 21]

            def encode_text(self, text):
                if text != "The answer is ":
                    raise AssertionError("Unexpected assistant prefix")
                return [30, 31]

            def generation_prompt(self, context, think, block):
                return [1, 1, 1, 10, 11, 12, 20, 21]

        m = BasilCPU.__new__(BasilCPU)
        m.tokenizer = TokenizerFixture()
        m.cfg = self.m.cfg
        m.block_size = 4
        m.pad_id = 1
        self.assertEqual(m.prompt_ids("task"), [1, 1, 1, 10, 11, 12, 20, 21])
        self.assertEqual(
            m.prompt_ids("task", answer_prefix="The answer is "),
            [1, 10, 11, 12, 20, 21, 30, 31],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    args, remaining = parser.parse_known_args()
    UPSTREAM = args.upstream.resolve()
    unittest.main(argv=[sys.argv[0], *remaining])
