import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_hybrid_module_set_v0_6 as hybrid
from tests.test_arc_affine_periodic_v0_1 import fixture
from tests.test_arc_shape_multiplicity_v0_1 import fixture as shape_fixture
from tests.test_arc_masked_reflection_v0_1 import fixture as reflection_fixture
from tests.test_arc_marker_projection_v0_1 import fixture as marker_fixture
from tests.test_arc_periodic_repair_v0_1 import fixture as periodic_fixture
from tests.test_arc_object_count_bar_v0_2 import fixture as count_fixture


class HybridV6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the already verified frozen checkpoints once; exercise synthetic inputs below.
        cls.old,_,_ = hybrid.previous.load(Path("configs/arc_hybrid_module_set_v0_5.json"))

    def setUp(self):
        config = json.loads(Path("configs/arc_affine_periodic_v0_1.json").read_text())
        self.module = hybrid.ModuleSet(copy.deepcopy(self.old),config)

    def test_same_trained_runtime_is_shared(self):
        self.assertIs(self.module.affine.consensus.runtime,self.module.previous.learned.runtime)

    def test_all_six_families_fit_and_predict(self):
        groups = [("affine",[fixture(),fixture(4)]),
                  ("multiplicity",[shape_fixture(),shape_fixture(7,1)]),
                  ("reflection",[reflection_fixture(),reflection_fixture(3,8)]),
                  ("marker",[marker_fixture(),marker_fixture(4,1)]),
                  ("periodic",[periodic_fixture(),periodic_fixture(8,(2,3))]),
                  ("counting",[count_fixture(),count_fixture(4,2),count_fixture(3,2)])]
        for family,pairs in groups:
            bundle = self.module.fit(pairs)
            self.assertIn(family,bundle)
            for pair in pairs:
                self.assertEqual(self.module.predict(pair["input"],bundle)[0],pair["output"])

    def test_no_oracle_affine_fallback(self):
        pairs = [fixture(),fixture(4)]
        with patch.object(hybrid.affine.OracleConsensus,"__call__",side_effect=AssertionError("oracle fallback")):
            bundle = self.module.fit(pairs)
            self.assertEqual(self.module.predict(pairs[0]["input"],bundle)[0],pairs[0]["output"])
        wrong = hybrid.affine.NeuralConsensus(hybrid.affine.transfer.Runtime([0]*576))
        self.module.affine = hybrid.affine.AffineRepair(wrong,self.module.affine.config)
        self.assertIsNone(self.module.predict(pairs[0]["input"],bundle)[0])

    def test_affine_disagreement_and_refusal_do_not_override(self):
        bundle = {"multiplicity":{},"affine":{}}
        with patch.object(self.module.previous,"predict",return_value=([[1]],None)):
            with patch.object(self.module.affine,"execute",return_value=([[2]],None)):
                self.assertEqual(self.module.predict([[0]],bundle),
                                 (None,"cross_module_prediction_disagreement"))
            with patch.object(self.module.affine,"execute",return_value=(None,"ambiguous")):
                self.assertEqual(self.module.predict([[0]],bundle),
                                 (None,"neural_affine_refused:ambiguous"))

    def test_old_refusal_is_not_overridden(self):
        with patch.object(self.module.previous,"predict",return_value=(None,"old_refusal")):
            with patch.object(self.module.affine,"execute") as predicted:
                self.assertEqual(self.module.predict([[0]],{"multiplicity":{},"affine":{}}),
                                 (None,"old_refusal"))
                predicted.assert_not_called()

    def test_omitted_pair_isolation(self):
        pairs = [fixture(),fixture(4)]
        rows = [{"pairs":pairs,"source_indices":[1],"canonical_sha256":"fixture"}]
        with patch.object(self.module,"fit",wraps=self.module.fit) as observed:
            result = hybrid.evaluation.evaluate(self.module,rows)
        for index,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[index] for pair in call.args[0]))
        self.assertEqual(result["all_omitted_demonstrations_exact_tasks"],1)

    def test_empty_unknown_and_hash_guard(self):
        self.assertEqual(self.module.predict([[0]],{}),(None,"no_fitted_module"))
        self.assertEqual(self.module.predict([[0]],{"unknown":{}}),(None,"unknown_module_family"))
        with self.assertRaisesRegex(RuntimeError,"Frozen component"):
            hybrid.check_components({"components":{"x":{"path":"configs/arc_hybrid_module_set_v0_6.json","sha256":"0"*64}}})


if __name__ == "__main__":
    unittest.main()
