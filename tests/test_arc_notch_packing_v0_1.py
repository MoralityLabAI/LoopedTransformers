import copy
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_notch_packing_v0_1 as subject


def fixture(length=3, turns=0):
    grid = [[0]*9 for _ in range(8)]
    for r in range(3):
        grid[r] = [2]*9
    for r,c in ((1,2),(2,2),(2,6),(2,7)):
        grid[r][c] = 0
    output = copy.deepcopy(grid)
    for r in range(8-length,8):
        grid[r][0] = 5
    for r in (6,7):
        for c in (3,4):
            grid[r][c] = 5
    for r in range(1,1+length):
        output[r][2] = 1
    for r in (2,3):
        for c in (6,7):
            output[r][c] = 1
    for _ in range(turns):
        grid = [list(row) for row in zip(*grid[::-1])]
        output = [list(row) for row in zip(*output[::-1])]
    return {"input":grid, "output":output}


def two_notches(identical=False):
    grid = [[0]*6 for _ in range(7)]
    grid[0] = [2]*6
    grid[1] = [2,0,2,2,0,2]
    for r in (4,5):
        grid[r][0] = grid[r][3] = 5
    if not identical:
        grid[6][3] = 5
    return grid


class NotchPackingTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("configs/arc_notch_packing_v0_1.json").read_text())
        self.program = {"host_color":2,"piece_color":5,"placed_color":1}

    def test_unique_all_edges_and_all_omitted_folds(self):
        pairs = [fixture(3,t) for t in range(4)]
        result = subject.evaluate(pairs,self.config)
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertEqual(result["rule"],{"programs":[self.program]})
        for trace in result["canonical_traces"]:
            self.assertTrue(trace["events"]["stats"]["search_complete"])
            self.assertEqual(trace["events"]["stats"]["distinct_footprints_observed"],1)

    def test_unseen_piece_extent_not_stored_in_program(self):
        rule = subject.fit([fixture(),fixture(4,1)],self.config)[0]
        self.assertEqual(rule,{"programs":[self.program]})
        pair = fixture(5)
        self.assertEqual(subject.execute(pair["input"],rule,self.config)[0],pair["output"])

    def test_input_immutable_and_certificate_replay_independent_of_search(self):
        pair = fixture()
        original = copy.deepcopy(pair)
        output,trace = subject.draw(pair["input"],self.program,self.config,True)
        self.assertEqual(output,pair["output"])
        self.assertEqual(pair,original)
        with patch.object(subject,"search",side_effect=AssertionError("No search in checker")), \
             patch.object(subject,"placement_candidates",side_effect=AssertionError("No candidates in checker")):
            self.assertTrue(subject.verify_certificate(pair["input"],self.program,output,
                                                       trace["witnesses"][0],self.config))
        self.assertTrue(any(r>trace["host_box"][1] for p in trace["witnesses"][0]
                            for r,c in p["destination_cells"]))

    def test_ambiguity_refuses_even_when_target_selects_a_witness(self):
        grid = two_notches()
        planned = subject.plan(grid,2,5,self.config)
        self.assertEqual(planned["reason"],"ambiguous_placement")
        self.assertEqual(len(planned["witnesses"]),2)
        outputs = [subject.render(grid,self.program,w) for w in planned["witnesses"]]
        self.assertNotEqual(*outputs)
        for output in outputs:
            self.assertIsNone(subject.fit([{"input":grid,"output":output}],self.config)[0])
        self.assertEqual(subject.execute(grid,{"programs":[self.program]},self.config)[1],"ambiguous_placement")

    def test_identical_piece_assignments_with_one_footprint_agree(self):
        grid = two_notches(True)
        output,trace = subject.draw(grid,self.program,self.config,True)
        self.assertEqual(trace["stats"]["complete_assignments"],2)
        self.assertEqual(trace["stats"]["distinct_footprints_observed"],1)
        self.assertTrue(trace["stats"]["search_complete"])
        self.assertEqual(sum(v==1 for row in output for v in row),4)

    def test_budget_after_first_solution_still_refuses(self):
        self.config["grammar"]["maximum_search_nodes"] = 4
        grid = two_notches(True)
        planned = subject.plan(grid,2,5,self.config)
        self.assertEqual(planned["reason"],"search_budget_exceeded")
        self.assertEqual(planned["stats"]["complete_assignments"],1)
        self.assertEqual(planned["stats"]["entered_nodes"],4)
        self.assertFalse(planned["stats"]["search_complete"])
        output = subject.render(grid,self.program,planned["witnesses"][0])
        self.assertEqual(subject.fit([{"input":grid,"output":output}],self.config)[1],"search_budget_exceeded")

    def test_candidate_and_zero_node_budgets_cannot_partially_accept(self):
        self.config["grammar"]["maximum_placement_attempts_per_piece"] = 1
        self.assertEqual(subject.fit([fixture()],self.config)[1],"placement_budget_exceeded")
        self.config["grammar"]["maximum_placement_attempts_per_piece"] = 900
        self.config["grammar"]["maximum_search_nodes"] = 0
        self.assertEqual(subject.fit([fixture()],self.config)[1],"search_budget_exceeded")

    def test_no_solution_and_unused_piece_refuse(self):
        grid = fixture(1)["input"]
        self.assertEqual(subject.plan(grid,2,5,self.config)["reason"],"no_complete_placement")
        grid = fixture()["input"]
        for r in (4,5):
            for c in (6,7):
                grid[r][c] = 5
        self.assertEqual(subject.plan(grid,2,5,self.config)["reason"],"no_complete_placement")

    def test_palette_connectivity_edge_and_box_validation(self):
        grid = fixture()["input"]
        grid[4][8] = 8
        self.assertEqual(subject.plan(grid,2,5,self.config)["reason"],"unsupported_input_palette")
        grid[4][8] = 2
        self.assertEqual(subject.plan(grid,2,5,self.config)["reason"],"host_not_connected")
        grid = [[0]+row+[0] for row in fixture()["input"]]
        grid = [[0]*11]+grid+[[0]*11]
        self.assertEqual(subject.plan(grid,2,5,self.config)["reason"],"host_not_edge_anchored")
        grid = fixture()["input"]
        grid[1][2] = 5
        self.assertEqual(subject.plan(grid,2,5,self.config)["reason"],"piece_inside_host_box")

    def test_representation_bounds(self):
        for key,value,reason in (("maximum_pieces",1,"unsupported_piece_count"),
                                 ("maximum_piece_area",2,"unsupported_piece_area"),
                                 ("maximum_holes",1,"unsupported_hole_count")):
            config = copy.deepcopy(self.config)
            config["grammar"][key] = value
            self.assertEqual(subject.plan(fixture()["input"],2,5,config)["reason"],reason)

    def test_certificate_corruption_detected(self):
        pair = fixture()
        output,trace = subject.draw(pair["input"],self.program,self.config,True)
        certificate = trace["witnesses"][0]
        corruptions = []
        wrong = copy.deepcopy(certificate)
        wrong[0]["translation"][0] += 1
        corruptions.append(wrong)
        wrong = copy.deepcopy(certificate)
        wrong[1]["piece_id"] = wrong[0]["piece_id"]
        corruptions.append(wrong)
        wrong = copy.deepcopy(certificate)
        wrong[0]["destination_cells"].pop()
        corruptions.append(wrong)
        corruptions.append(certificate[:1])
        for wrong in corruptions:
            with self.assertRaises(ValueError):
                subject.verify_certificate(pair["input"],self.program,output,wrong,self.config)
        wrong_output = copy.deepcopy(output)
        wrong_output[7][7] = 1
        with self.assertRaisesRegex(ValueError,"output mismatch"):
            subject.verify_certificate(pair["input"],self.program,wrong_output,certificate,self.config)

    def test_independent_cartesian_search_matches_dfs(self):
        for grid in (fixture()["input"],fixture(1)["input"],two_notches(),two_notches(True)):
            frozen = subject.base.freeze([grid],subject.base.LIMITS)[0]
            h,w,host,holes,pieces,_ = subject.prepare(frozen,2,5,self.config["grammar"])
            # Generate candidates independently with translated coordinate sets.
            choices = []
            for part in pieces:
                values = []
                for dr in range(-h,h):
                    for dc in range(-w,w):
                        cells = {(r+dr,c+dc) for r,c in part.cells}
                        if (all(0<=r<h and 0<=c<w for r,c in cells) and
                            not cells & host and cells & holes):
                            values.append(cells)
                choices.append(values)
            footprints = set()
            for assignment in itertools.product(*choices):
                union = set().union(*assignment)
                if len(union) == sum(len(s) for s in assignment) and holes <= union:
                    footprints.add(frozenset(union))
            planned = subject.plan(grid,2,5,self.config)
            expected = "no_complete_placement" if not footprints else (
                None if len(footprints)==1 else "ambiguous_placement")
            self.assertEqual(planned["reason"],expected)

    def test_omitted_target_isolation(self):
        pairs = [fixture(),fixture(4,1)]
        before = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][7][7] = 9
        after = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        for key in ("rule","prediction","fit_search_audit","inference_search_audit"):
            self.assertEqual(before[key],after[key])
        self.assertFalse(after["exact"])

    def test_every_retained_program_must_agree_and_produce(self):
        other = dict(self.program,placed_color=7)
        rule = {"programs":[self.program,other]}
        self.assertEqual(subject.execute(fixture()["input"],rule,self.config)[1],"program_prediction_disagreement")
        with patch.object(subject,"draw",side_effect=[([[1]],None),subject.base.Unsupported("unsupported")]):
            self.assertEqual(subject.execute([[0]],rule,self.config)[1],"unsupported")

    def test_budget_interpretation_cannot_be_hidden_by_target_mismatch(self):
        # Every role/input search is checked, even after a target mismatch.
        incomplete = {"reason":"search_budget_exceeded","stats":{},"witnesses":[]}
        mismatch = {"reason":"no_complete_placement","stats":{},"witnesses":[]}
        with patch.object(subject,"plan",side_effect=[mismatch,incomplete]):
            self.assertEqual(subject.fit([fixture(),fixture(4)],self.config)[1],"search_budget_exceeded")

    def test_empty_invalid_shape_program_and_program_budget(self):
        self.assertEqual(subject.fit([],self.config)[1],"no_training_demonstrations")
        pair = {"input":[[2,0,5]],"output":[[1]]}
        self.assertEqual(subject.fit([pair],self.config)[1],"shape_change_unsupported")
        self.assertEqual(subject.execute([[0]],{"programs":[]},self.config)[1],"empty_version_space")
        for program in (dict(self.program,host_color=0),dict(self.program,piece_color=2),
                        dict(self.program,hidden_shape=[])):
            with self.assertRaises(ValueError):
                subject.draw([[0]],program,self.config)
        self.config["grammar"]["maximum_program_attempts"] = 1
        self.assertEqual(subject.fit([fixture()],self.config)[1],"program_budget_exceeded")

    def test_cached_plan_cannot_be_mutated_by_caller(self):
        grid = fixture()["input"]
        first = subject.plan(grid,2,5,self.config)
        saved = copy.deepcopy(first)
        first["witnesses"].clear()
        first["stats"]["entered_nodes"] = -1
        self.assertEqual(subject.plan(grid,2,5,self.config),saved)


if __name__ == "__main__":
    unittest.main()

