import copy
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import learned_notch_controller_v0_1 as subject
from tests.test_arc_notch_packing_v0_1 import fixture, two_notches


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.config,self.teacher_config = subject.load_config()
        self.program = {"host_color":2,"piece_color":5,"placed_color":1}
        self.pair = fixture()
        self.prob = subject.problem(self.pair["input"],self.program,self.teacher_config)
        torch.set_num_threads(1)

    def test_canonical_dihedral_groups_disjoint(self):
        cells = [(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)]
        reference = subject.canonical_shape(cells)
        for sy,sx in itertools.product((-1,1),repeat=2):
            self.assertEqual(subject.canonical_shape([(sy*c+8,sx*r-3) for r,c in cells]),reference)
        pools = subject.shape_library()
        keys = {k:{shape["group"] for shape in shapes} for k,shapes in pools.items()}
        self.assertTrue(all(keys.values()))
        for a,b in itertools.combinations(keys,2):
            self.assertFalse(keys[a]&keys[b])

    def test_generator_deterministic_geometry_and_constructed_outputs(self):
        config = copy.deepcopy(self.config)
        for split in ("train","test","extrapolation"):
            config["generator"][split+"_cases"] = 3
        cases = subject.make_cases(config)
        self.assertEqual(cases,subject.make_cases(config))
        for case in cases:
            prob = subject.problem(case["input"],case["program"],self.teacher_config)
            oracle = subject.Oracle(prob,100000)
            certificate = oracle.assignment()
            self.assertIsNotNone(certificate)
            output = subject.teacher.render(case["input"],case["program"],certificate)
            self.assertTrue(subject.teacher.verify_certificate(case["input"],case["program"],
                                                                output,certificate,self.teacher_config))
            expected_count = 5 if case["split"]=="extrapolation" else len(prob["pieces"])
            self.assertEqual(len(prob["pieces"]),expected_count)
            self.assertIn(case["turns"],(2,3) if case["split"]=="extrapolation" else (0,1))

    def test_oracle_matches_cartesian_completion_labels(self):
        for grid in (fixture()["input"],fixture(1)["input"],two_notches(),two_notches(True)):
            prob = subject.problem(grid,self.program,self.teacher_config)
            oracle = subject.Oracle(prob,100000)
            def brute(remaining,occupied):
                for assignment in itertools.product(*(prob["candidates"][i] for i in remaining)):
                    used = occupied
                    for p in assignment:
                        if used&p["bits"]:
                            break
                        used |= p["bits"]
                    else:
                        if used&prob["holes"] == prob["holes"]:
                            return True
                return False
            root = tuple(range(len(prob["pieces"])))
            self.assertEqual(oracle.feasible(root,0),brute(root,0))
            legal,chosen = subject.legal_state(prob,root,0)
            rest = tuple(i for i in root if i!=chosen)
            for _,p in legal[chosen]:
                self.assertEqual(oracle.feasible(rest,p["bits"]),brute(rest,p["bits"]))

    def test_node_and_candidate_budgets_report_incomplete(self):
        with self.assertRaisesRegex(subject.teacher.base.Unsupported,"teacher_node_budget"):
            subject.Oracle(self.prob,0).assignment()
        with self.assertRaisesRegex(subject.teacher.base.Unsupported,"candidate_token_limit"):
            subject.encode(self.prob,(0,1),0,0)

    def test_state_samples_include_labels_without_target_input(self):
        oracle = subject.Oracle(self.prob,100000)
        states = subject.sample_states(self.prob,self.config["generator"],123,oracle)
        self.assertGreater(len(states),1)
        all_labels = {value for state in states for _,value in state["labels"]}
        self.assertEqual(all_labels,{0,1})
        self.assertTrue(any(state["occupied"] for state in states))
        for state in states:
            self.assertNotIn("target",state)
            self.assertNotIn("output",state)

    def test_encoding_uses_own_occupied_state_and_no_teacher(self):
        root = tuple(range(len(self.prob["pieces"])))
        with patch.object(subject.Oracle,"feasible",side_effect=AssertionError("No labels in features")):
            x,entries,chosen = subject.encode(self.prob,root,0,256)
        self.assertEqual(x.shape[1],1812)
        self.assertEqual(int(x[0,900:1800].sum()),4)
        p = next(p for i,j,p in entries if i==chosen)
        rest = tuple(i for i in root if i!=chosen)
        after,new_entries,_ = subject.encode(self.prob,rest,p["bits"],256)
        self.assertLess(int(after[0,900:1800].sum()),4)
        self.assertTrue(all(not q["bits"]&p["bits"] for i,j,q in new_entries))

    def test_model_shapes_gradients_and_parameter_match(self):
        root = tuple(range(len(self.prob["pieces"])))
        x,_,_ = subject.encode(self.prob,root,0,256)
        counts = {}
        for policy in self.config["policies"]:
            model = subject.Controller(self.config,policy)
            logits = model(x[None],torch.zeros((1,len(x)),dtype=torch.bool))
            self.assertEqual(tuple(logits.shape),(1,len(x)))
            logits.sum().backward()
            self.assertIsNotNone(model.encoder.weight.grad)
            counts[policy] = sum(p.numel() for p in model.parameters())
        self.assertEqual(counts["tied_transformer"],counts["single_visit"])
        self.assertLess(abs(counts["pooled_mlp"]/counts["tied_transformer"]-1),0.01)

    def test_padding_does_not_change_valid_token_outputs(self):
        x,_,_ = subject.encode(self.prob,(0,1),0,256)
        padded = torch.cat((x,torch.full((3,1812),999.0)))
        for policy in self.config["policies"]:
            model = subject.Controller(self.config,policy).eval()
            with torch.no_grad():
                a = model(x[None],torch.zeros((1,len(x)),dtype=torch.bool))
                b = model(padded[None],torch.tensor([[False]*len(x)+[True]*3]))
            self.assertTrue(torch.allclose(a,b[:,:len(x)],atol=1e-5))

    def test_runtime_has_no_search_and_literal_bad_choices_are_not_repaired(self):
        class BadChoice:
            def __call__(self,x,padding):
                return 1+x[:,:,1805]*100
        with patch.object(subject.Oracle,"feasible",side_effect=AssertionError("Runtime search")), \
             patch.object(subject.teacher,"search",side_effect=AssertionError("Runtime search")), \
             patch.object(subject.teacher,"_plan",side_effect=AssertionError("Runtime search")):
            result = subject.rollout(self.prob,self.program,self.teacher_config,self.config,BadChoice())
        self.assertIsNone(result["prediction"])
        self.assertTrue(result["decisions"])
        occupied = 0
        for decision in result["decisions"]:
            p = self.prob["candidates"][decision["piece_id"]][decision["candidate_index"]]
            occupied |= p["bits"]
            self.assertEqual(decision["occupied"],occupied)

    def test_negative_logits_refuse_without_symbolic_fallback(self):
        class Refuse:
            def __call__(self,x,padding):
                return torch.full(x.shape[:2],-1.0)
        result = subject.rollout(self.prob,self.program,self.teacher_config,self.config,Refuse())
        self.assertEqual(result["reason"],"model_refused")
        self.assertEqual(result["decisions"],[])
        self.assertIsNone(result["prediction"])

    def test_training_batch_targets_only_selected_piece(self):
        states = subject.sample_states(self.prob,self.config["generator"],123,subject.Oracle(self.prob,100000))
        rows = [("fixture",s) for s in states]
        x,pad,y = subject.batch(rows,{"fixture":self.prob},self.config)
        self.assertTrue(torch.equal(y>=0,(x[:,:,1800]==1)&~pad))
        self.assertTrue(torch.all(y[pad]==-1))


if __name__ == "__main__":
    unittest.main()

