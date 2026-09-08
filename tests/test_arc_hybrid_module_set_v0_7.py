import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_hybrid_module_set_v0_7 as hybrid
from tests.test_arc_marker_axis_reflection_v0_1 import fixture
from tests.test_arc_affine_periodic_v0_1 import fixture as affine_fixture
from tests.test_arc_shape_multiplicity_v0_1 import fixture as shape_fixture
from tests.test_arc_masked_reflection_v0_1 import fixture as reflection_fixture
from tests.test_arc_marker_projection_v0_1 import fixture as marker_fixture
from tests.test_arc_periodic_repair_v0_1 import fixture as periodic_fixture
from tests.test_arc_object_count_bar_v0_2 import fixture as count_fixture


class HybridV7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old,_,_ = hybrid.previous.load(Path("configs/arc_hybrid_module_set_v0_6.json"))

    def setUp(self):
        config = json.loads(Path("configs/arc_marker_axis_reflection_v0_1.json").read_text())
        self.module = hybrid.ModuleSet(copy.deepcopy(self.old),config)

    def test_all_seven_families_fit_and_predict(self):
        groups = [("marker_axis",[fixture(),fixture(6,"transpose")]),
                  ("affine",[affine_fixture(),affine_fixture(4)]),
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

    def test_trained_runtime_sharing_preserved(self):
        self.assertIs(self.module.previous.affine.consensus.runtime,
                      self.module.previous.previous.learned.runtime)

    def test_new_family_disagreement_and_refusal_do_not_override(self):
        bundle = {"affine":{},"marker_axis":{}}
        with patch.object(self.module.previous,"predict",return_value=([[1]],None)):
            with patch.object(hybrid.boundary,"execute",return_value=([[2]],None)):
                self.assertEqual(self.module.predict([[0]],bundle),(None,"cross_module_prediction_disagreement"))
            with patch.object(hybrid.boundary,"execute",return_value=(None,"geometry")):
                self.assertEqual(self.module.predict([[0]],bundle),(None,"marker_axis_refused:geometry"))

    def test_old_refusal_is_not_overridden(self):
        with patch.object(self.module.previous,"predict",return_value=(None,"old_refusal")):
            with patch.object(hybrid.boundary,"execute") as predicted:
                self.assertEqual(self.module.predict([[0]],{"affine":{},"marker_axis":{}}),(None,"old_refusal"))
                predicted.assert_not_called()

    def test_omitted_pair_isolation(self):
        pairs = [fixture(),fixture(6,"transpose")]
        rows = [{"pairs":pairs,"source_indices":[1],"canonical_sha256":"fixture"}]
        with patch.object(self.module,"fit",wraps=self.module.fit) as observed:
            result = hybrid.evaluation.evaluate(self.module,rows)
        for index,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[index] for pair in call.args[0]))
        self.assertEqual(result["all_omitted_demonstrations_exact_tasks"],1)

    def test_unsupported_geometry_refuses_joint_prediction(self):
        bundle = self.module.fit([fixture(),fixture(6,"transpose")])
        source = fixture()["input"]
        source[3][8] = 4  # Foreground now spans both sides of the marker.
        output,reason = self.module.predict(source,bundle)
        self.assertIsNone(output)
        self.assertIn("no_supported_marker_boundary",reason)

    def test_empty_unknown_and_hash_guard(self):
        self.assertEqual(self.module.predict([[0]],{}),(None,"no_fitted_module"))
        self.assertEqual(self.module.predict([[0]],{"unknown":{}}),(None,"unknown_module_family"))
        with self.assertRaisesRegex(RuntimeError,"Frozen component"):
            hybrid.check_components({"components":{"x":{"path":"configs/arc_hybrid_module_set_v0_7.json","sha256":"0"*64}}})


if __name__ == "__main__":
    unittest.main()
