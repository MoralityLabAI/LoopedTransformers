import unittest
from research_gym.scripts.arc_visible_composition_v0_1 import search, replay, select_rows, decode_grid

LIMITS = dict(maximum_grid_height=30, maximum_grid_width=30, maximum_depth=3,
              maximum_operator_attempts_per_task=100, maximum_retained_states=50)
class CompositionTests(unittest.TestCase):
    def test_metadata_wrapped_grid_is_decoded_and_checked(self):
        wrapped = {"colors": [[1,2]], "height":1,"width":2,
                   "row_indices":[0],"column_indices":[0,1]}
        self.assertEqual(decode_grid(wrapped), [[1,2]])
        with self.assertRaises(ValueError):
            decode_grid(dict(wrapped, height=2))
        with self.assertRaises(ValueError):
            decode_grid(dict(wrapped, column_indices=[1,0]))
    def test_two_step_solution_replays_intermediate_state(self):
        operators = [("increment", lambda g: [[c+1 for c in r] for r in g])]
        pairs = [{"input":[[1]], "output":[[3]]}]
        result = search(pairs, operators, LIMITS)
        self.assertEqual(result["program"], ["increment","increment"])
        self.assertEqual(result["trace"], [[[[1]]],[[[2]]],[[[3]]]])
        self.assertEqual(replay(pairs,result["program"],operators,LIMITS),result["trace"])
    def test_all_demonstrations_must_agree(self):
        operators = [("increment", lambda g: [[c+1 for c in r] for r in g])]
        pairs = [{"input":[[1]],"output":[[2]]},{"input":[[3]],"output":[[5]]}]
        self.assertIsNone(search(pairs, operators, LIMITS)["program"])
    def test_bounds_and_identity_dedup(self):
        pairs = [{"input":[[1]],"output":[[9]]}]
        result = search(pairs, [("identity",lambda g:g)], LIMITS)
        self.assertEqual(result["retained_states"],1)
        self.assertEqual(result["attempts"],1)
        limited = dict(LIMITS, maximum_operator_attempts_per_task=1)
        result = search(pairs,[("increment",lambda g:[[g[0][0]+1]])],limited)
        self.assertEqual(result["attempts"],1)
        self.assertTrue(result["attempt_cap_hit"])
    def test_nonfit_and_augmented_rows_never_reach_pair_access(self):
        base = {"split":"fit","is_augmented":False,"label":"REFUSE","source_index":7,
                "source_indices":[7],"canonical_sha256":"x","pairs":[{"input":[[1]],"output":[[2]]}]}
        records = [{"split":"grouped_holdout"}, {"split":"calibration"},
                   dict(base,is_augmented=True), dict(base,label="solved"), base, base]
        selected = select_rows(records,{7})
        self.assertEqual(len(selected),1)
        self.assertEqual(select_rows([base],{8}),[])
    def test_mutating_operator_does_not_poison_sibling(self):
        def poison(g):
            g[0][0]=9
            raise ValueError("invalid")
        pairs=[{"input":[[1]],"output":[[2]]}]
        result=search(pairs,[("poison",poison),("increment",lambda g:[[g[0][0]+1]])],LIMITS)
        self.assertEqual(result["program"],["increment"])
        self.assertEqual(pairs[0]["input"],[[1]])

if __name__ == "__main__":
    unittest.main()
