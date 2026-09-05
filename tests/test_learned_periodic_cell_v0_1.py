import copy
import json
from pathlib import Path
import unittest
from research_gym.scripts import learned_periodic_cell_v0_1 as cell

CONFIG=json.loads(Path("configs/learned_periodic_cell_v0_1.json").read_text())
HYPOTHESES={"maximum_period":15}


class LearnedPeriodicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.histograms=cell.all_histograms()
        cls.truth=[cell.teacher(h) for h in cls.histograms]

    def test_ternary_index_is_bijective(self):
        self.assertEqual([cell.hist_index(h) for h in self.histograms],list(range(59049)))

    def test_training_scope_and_label_balance(self):
        x,y=cell.training_rows(CONFIG)
        self.assertEqual(len(x),391)
        self.assertEqual(len({tuple(r) for r in x.tolist()}),201)
        self.assertTrue(all(sum(n>0 for n in r)<=2 for r in x.tolist()))
        self.assertEqual(sum(c!=10 for c in y.tolist()),200)

    def test_teacher_count_semantics(self):
        for hist,label in zip(self.histograms,self.truth):
            expanded=[i for i,n in enumerate(hist) for _ in range(n)]
            expected=expanded[0] if len(expanded)>=2 and len(set(expanded))==1 else 10
            self.assertEqual(label,expected)

    def test_wrong_neural_symbol_is_not_corrected(self):
        grid=[[1]*4 for _ in range(4)]
        grid[0][0]=0
        hist=[0]*10
        hist[1]=2
        wrong=self.truth[:]
        wrong[cell.hist_index(hist)]=2
        output=cell.execute(grid,wrong,HYPOTHESES)
        self.assertIsNotNone(output)
        self.assertEqual(output[0][0],2)
        self.assertEqual(grid[0][0],0)

    def test_refusal_symbol_controls_execution(self):
        grid=[[1]*4 for _ in range(4)]
        grid[0][0]=0
        self.assertIsNone(cell.execute(grid,[10]*59049,HYPOTHESES))

    def test_ambiguous_periods_refuse(self):
        grid=[[1,0,1,0],[0,2,0,2],[1,0,1,0],[0,2,0,2]]
        self.assertIsNone(cell.execute(grid,self.truth,HYPOTHESES))

    def test_corpus_reproducible_and_unfiltered(self):
        a=cell.make_cases(CONFIG)
        self.assertEqual(a,cell.make_cases(CONFIG))
        self.assertEqual(len(a),130)
        self.assertEqual(sum(r["target"] is None for r in a),30)
        self.assertEqual(len({r["id"] for r in a}),130)

    def test_architectures_emit_eleven_classes(self):
        x,_=cell.training_rows(CONFIG)
        for policy in CONFIG["policies"]:
            model=cell.Cell(CONFIG,policy)
            self.assertEqual(tuple(model(x[:3]).shape),(3,11))


if __name__ == "__main__":
    unittest.main()
