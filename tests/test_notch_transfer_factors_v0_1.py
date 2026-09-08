from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import patch
from research_gym.scripts import notch_transfer_factors_v0_1 as subject


class FactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg,cls.config,cls.tc,cls.parent = subject.context()
        cls.cases = subject.make_cases(cls.reg,cls.parent["cases"])
        cls.index = {c["id"]:c for c in cls.cases}

    def test_registered_counts_unique_ids_and_determinism(self):
        self.assertEqual(len(self.cases),600)
        self.assertEqual(len(self.index),600)
        self.assertEqual(Counter(c["family"] for c in self.cases),
                         {"orientation":288,"depth":216,"shape_count":96})
        self.assertEqual(self.cases,subject.make_cases(self.reg,self.parent["cases"]))

    def test_rotation_round_trip_and_input_immutability(self):
        grid = [[1,2,3],[4,5,6]]
        before = deepcopy(grid)
        for k in range(4):
            self.assertEqual(subject.rotate(subject.rotate(grid,k),-k),grid)
        self.assertEqual(grid,before)
        self.assertIsNot(subject.rotate(grid,0),grid)

    def test_all_native_identity_cases_match_frozen_input_and_target(self):
        originals = {c["id"]:c for c in self.parent["cases"]}
        controls = [c for c in self.cases if c["identity_control"]]
        self.assertEqual(len(controls),144)
        for case in controls:
            original = originals[case["origin"]]
            for key in ("input","target","program"):
                self.assertEqual(case[key],original[key])

    def test_every_generated_target_has_independent_certificate(self):
        with patch.object(subject.base.Oracle,"feasible",side_effect=AssertionError("No search in target checker")):
            for case in self.cases:
                prob = subject.base.problem(case["input"],case["program"],self.tc)
                certificate = subject.target_certificate(case,prob,self.tc)
                self.assertEqual(len(certificate),len(prob["pieces"]))

    def test_host_depth_preserves_source_piece_positions_and_target_ink(self):
        originals = {c["id"]:c for c in self.parent["cases"]}
        def cells(grid,color):
            return {(r,c) for r,row in enumerate(grid) for c,v in enumerate(row) if v==color}
        for case in self.cases:
            if case["family"]!="depth":
                continue
            original = originals[case["origin"]]
            self.assertEqual(len(case["input"]),len(original["input"]))
            self.assertEqual(len(case["input"][0]),len(original["input"][0]))
            self.assertEqual(cells(case["input"],case["program"]["piece_color"]),
                             cells(original["input"],case["program"]["piece_color"]))
            self.assertEqual(cells(case["target"],case["program"]["placed_color"]),
                             cells(original["target"],case["program"]["placed_color"]))

    def test_count_prefixes_keep_existing_pieces_at_identical_positions(self):
        def cells(grid,color):
            return {(r,c) for r,row in enumerate(grid) for c,v in enumerate(row) if v==color}
        for replicate in range(8):
            for pool in self.reg["shape_count"]["shape_pools"]:
                for count in (3,4,5):
                    old = self.index[f"shape_count/{replicate}/{pool}/{count-1}"]
                    new = self.index[f"shape_count/{replicate}/{pool}/{count}"]
                    self.assertEqual([len(new["input"]),len(new["input"][0])],[18,26])
                    for name,key in (("input","piece_color"),("target","placed_color")):
                        self.assertLess(cells(old[name],old["program"][key]),cells(new[name],new["program"][key]))
                    self.assertEqual(old["dimensions"],new["dimensions"][:-1])
                    self.assertEqual(old["source_slots"],new["source_slots"][:-1])

    def test_shape_pools_match_dimensions_colors_and_slots(self):
        for replicate in range(8):
            for count in (2,3,4,5):
                trio = [self.index[f"shape_count/{replicate}/{pool}/{count}"]
                        for pool in self.reg["shape_count"]["shape_pools"]]
                for key in ("dimensions","source_slots","program"):
                    self.assertEqual(trio[0][key],trio[1][key])
                    self.assertEqual(trio[0][key],trio[2][key])
                for i,j in ((0,1),(0,2),(1,2)):
                    self.assertFalse(set(trio[i]["shape_groups"])&set(trio[j]["shape_groups"]))

    def test_corrupt_target_certificate_refuses(self):
        case = deepcopy(self.cases[0])
        prob = subject.base.problem(case["input"],case["program"],self.tc)
        for r,row in enumerate(case["target"]):
            for c,value in enumerate(row):
                if value==case["program"]["placed_color"]:
                    case["target"][r][c] = 0
                    with self.assertRaises((ValueError,RuntimeError)):
                        subject.target_certificate(case,prob,self.tc)
                    return
        self.fail("No placed ink in fixture")

    def test_paired_losses_gains_and_denominators(self):
        records = []
        for origin,a,b in (("a",True,False),("b",False,True),("c",True,True),("d",False,False)):
            for level,value in ((4,a),(3,b)):
                records.append({"family":"depth","origin":origin,"split":"train","level":level,
                                "reference_level":4,"valid_placement":value,"exact_target":value,
                                "reason":None if value else "refused"})
        paired = subject.paired(records)["depth/train/4->3"]
        self.assertEqual(paired["pairs"],4)
        for key in ("both_valid","both_failed","gained","lost"):
            self.assertEqual(paired[key],1)
        self.assertEqual(paired["valid_rate_delta"],0)
        self.assertEqual(subject.summary(records)["depth/train/3"]["cases"],4)

    def test_shape_and_count_pairs_have_correct_references(self):
        rows = []
        for pool in ("train","test"):
            for count in (2,3):
                rows.append({"family":"shape_count","origin":"r","split":pool,"pool":pool,
                             "level":count,"reference_level":2,
                             "valid_placement":pool=="train","exact_target":pool=="train","reason":None})
        result = subject.paired(rows)
        self.assertEqual(result["shape_pool/3/train->test"]["lost"],1)
        self.assertEqual(result["shape_count/test/2->3"]["both_failed"],1)

    def test_unregistered_checkpoint_and_parent_hash_guard(self):
        with self.assertRaises(ValueError):
            subject.result_path(self.reg,"unknown",457)
        with patch.object(subject.teacher.base,"sha",return_value="0"*64):
            with self.assertRaisesRegex(RuntimeError,"Frozen controller"):
                subject.context()

    def test_saved_corpus_and_target_certificates_replay(self):
        reg,config,tc,parent,cases,receipt = subject.prepared()
        self.assertEqual(cases,self.cases)
        references = {r["id"]:r for r in receipt["references"]}
        self.assertEqual(len(references),600)
        self.assertEqual(receipt["identity_controls"],144)
        self.assertEqual(receipt["reference_budget_failures"],0)
        for case in cases:
            prob = subject.base.problem(case["input"],case["program"],tc)
            self.assertEqual(subject.target_certificate(case,prob,tc),
                             references[case["id"]]["target_certificate"])
            self.assertEqual(references[case["id"]]["reference"]["status"],"valid")


if __name__=="__main__":
    unittest.main()
