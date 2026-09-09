import unittest
from fractions import Fraction
import random
import torch
from research_gym.scripts.specialist_value_pilot_v0_1 import (
    Tiny, actions, boolean_ref, correct, encode, make_case, math_ref,
    search_math, solvable, web_ref,
)


class PilotContracts(unittest.TestCase):
    def test_boolean_semantics(self):
        self.assertTrue(boolean_ref("(True and (not False))"))
        self.assertFalse(boolean_ref("(False or (not True))"))
        with self.assertRaises(ValueError):
            boolean_ref("1+2")

    def test_math_grammar(self):
        self.assertEqual(math_ref("8/(3-8/3)",[3,3,8,8]),24)
        for expr, numbers in [("2**3",[2,3]),("5//2",[5,2]),("-2+3",[2,3]),("2+2",[2,3])]:
            with self.assertRaises(ValueError):
                math_ref(expr,numbers)
        with self.assertRaises(ZeroDivisionError):
            math_ref("1/(2-2)",[1,2,2])

    def test_complete_search_grouped_solution(self):
        self.assertTrue(solvable(tuple(map(Fraction,[3,3,8,8])),Fraction(24)))
        self.assertFalse(solvable(tuple(map(Fraction,[1,1])),Fraction(24)))

    def test_search_and_number_conservation(self):
        row=dict(numbers=[2,3,4],target=20)
        answer,meta=search_math(row,None)
        self.assertTrue(correct(dict(row,family="math"),answer))
        self.assertLessEqual(meta["expanded_states"],32)
        for _,expressions,_ in actions(list(map(Fraction,[2,3]))):
            math_ref(expressions[-1],[2,3])

    def test_generated_contracts_not_experiment_corpus(self):
        rng=random.Random(991)
        for family in ("boolean","web","math"):
            for stratum in ("train","validation","in_range","longer","composition"):
                found=0
                for _ in range(100):
                    row=make_case(rng,family,stratum)
                    if row is None: continue
                    found+=1
                    if family=="math":
                        self.assertEqual(math_ref(row["witness"],row["numbers"]),row["target"])
                    elif family=="web":
                        self.assertEqual(int(web_ref(row)),row["label"])
                    else:
                        self.assertEqual(int(boolean_ref(row["x"])),row["label"])
                    if found==3: break
                self.assertEqual(found,3)

    def test_ambiguous_graph_refuses(self):
        row=dict(anchor="A",anchor_value=1,nodes=["A","B"],edges=[],query="B")
        with self.assertRaises(ValueError):
            web_ref(row)
        row["edges"]=[("A","B",True),("A","B",False)]
        with self.assertRaises(ValueError):
            web_ref(row)

    def test_padding_and_small_model(self):
        torch.set_num_threads(1); torch.manual_seed(1)
        model=Tiny().eval()
        self.assertLess(sum(p.numel() for p in model.parameters()),50000)
        with torch.no_grad():
            one=model(*encode(["True"]))
            many=model(*encode(["True","(True and False)"]))
        self.assertTrue(torch.allclose(one[0],many[0],atol=1e-5))
        with self.assertRaises(ValueError):
            encode(["a"*191])
        with self.assertRaises(ValueError):
            encode([""])

if __name__=="__main__":
    unittest.main()
