import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_hybrid_module_set_v0_5 as hybrid
from research_gym.scripts import arc_hybrid_module_set_v0_2 as v2
from research_gym.scripts import arc_hybrid_module_set_v0_3 as v3
from research_gym.scripts import learned_periodic_cell_v0_1 as periodic
from tests.test_arc_shape_multiplicity_v0_1 import fixture
from tests.test_arc_masked_reflection_v0_1 import fixture as reflection_fixture
from tests.test_arc_marker_projection_v0_1 import fixture as marker_fixture
from tests.test_arc_periodic_repair_v0_1 import fixture as periodic_fixture
from tests.test_arc_object_count_bar_v0_2 import fixture as count_fixture


class HybridV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.periodic_table = [periodic.teacher(h) for h in periodic.all_histograms()]
        cls.relational_table = [hybrid.neural.cell.semantic_target(s,i)
                                for s,i in hybrid.neural.cell.local_examples()]

    def setUp(self):
        def config(name):
            return json.loads(Path("configs/"+name+".json").read_text())
        old = v2.ModuleSet(self.periodic_table,config("arc_periodic_repair_v0_1")["hypotheses"],
                          config("arc_marker_projection_v0_1"),config("arc_object_count_bar_v0_2"))
        old = v3.ModuleSet(old,config("arc_masked_reflection_v0_1"))
        learned = hybrid.neural.LearnedMultiplicity(
            self.relational_table,config("arc_shape_multiplicity_v0_1"),
            config("arc_neural_multiplicity_transfer_v0_1"))
        self.module = hybrid.ModuleSet(old,learned)

    def test_five_families_preserved(self):
        groups = [
            ("multiplicity",[fixture(),fixture(7,1)]),
            ("reflection",[reflection_fixture(),reflection_fixture(3,8)]),
            ("marker",[marker_fixture(),marker_fixture(4,1)]),
            ("periodic",[periodic_fixture(),periodic_fixture(8,(2,3))]),
            ("counting",[count_fixture(),count_fixture(4,2),count_fixture(3,2)])]
        for family,pairs in groups:
            bundle = self.module.fit(pairs)
            self.assertIn(family,bundle)
            for pair in pairs:
                self.assertEqual(self.module.predict(pair["input"],bundle)[0],pair["output"])

    def test_symbolic_multiplicity_is_not_called(self):
        with patch.object(hybrid.neural.teacher,"fit",side_effect=AssertionError("symbolic fit")):
            with patch.object(hybrid.neural.teacher,"execute",side_effect=AssertionError("symbolic execute")):
                with patch.object(hybrid.neural.teacher,"features",side_effect=AssertionError("symbolic grouping")):
                    pairs = [fixture(),fixture(7,1)]
                    bundle = self.module.fit(pairs)
                    self.assertIn("multiplicity",bundle)
                    self.assertEqual(self.module.predict(pairs[0]["input"],bundle)[0],pairs[0]["output"])

    def test_wrong_neural_semantics_are_not_repaired(self):
        pair = fixture()
        bundle = self.module.fit([pair,fixture(7,1)])
        self.module.learned = hybrid.neural.LearnedMultiplicity(
            [0]*576,self.module.learned.teacher_config,self.module.learned.transfer_config)
        output,_ = self.module.predict(pair["input"],bundle)
        self.assertNotEqual(output,pair["output"])
        self.assertNotIn("multiplicity",self.module.fit([pair,fixture(7,1)]))

    def test_neural_refusal_or_disagreement_cannot_override_old_family(self):
        bundle = {"reflection":{},"multiplicity":{}}
        with patch.object(self.module.previous,"predict",return_value=([[1]],None)):
            with patch.object(self.module.learned,"execute",return_value=([[2]],None)):
                self.assertEqual(self.module.predict([[9]],bundle),
                                 (None,"cross_module_prediction_disagreement"))
            with patch.object(self.module.learned,"execute",return_value=(None,"ambiguous")):
                self.assertEqual(self.module.predict([[9]],bundle),
                                 (None,"neural_multiplicity_refused:ambiguous"))

    def test_old_refusal_is_not_overridden(self):
        with patch.object(self.module.previous,"predict",return_value=(None,"old_refusal")):
            with patch.object(self.module.learned,"execute") as learned:
                self.assertEqual(self.module.predict([[9]],{"reflection":{},"multiplicity":{}}),
                                 (None,"old_refusal"))
                learned.assert_not_called()

    def test_omitted_pair_isolation(self):
        pairs = [fixture(),fixture(7,1)]
        rows = [{"pairs":pairs,"source_indices":[1],"canonical_sha256":"fixture"}]
        with patch.object(self.module,"fit",wraps=self.module.fit) as observed:
            result = hybrid.evaluation.evaluate(self.module,rows)
        for index,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[index] for pair in call.args[0]))
        self.assertEqual(result["all_omitted_demonstrations_exact_tasks"],1)

    def test_symbolic_predecessor_and_unknown_family_rejected(self):
        with patch.object(self.module.previous,"fit",return_value={"multiplicity":{}}):
            with self.assertRaisesRegex(RuntimeError,"Symbolic multiplicity"):
                self.module.fit([fixture()])
        self.assertEqual(self.module.predict([[0]],{"unknown":{}}),(None,"unknown_module_family"))
        self.assertEqual(self.module.predict([[0]],{}),(None,"no_fitted_module"))


if __name__ == "__main__":
    unittest.main()
