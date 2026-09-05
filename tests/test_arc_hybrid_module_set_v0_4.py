import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_hybrid_module_set_v0_4 as hybrid
from research_gym.scripts import learned_periodic_cell_v0_1 as periodic
from tests.test_arc_shape_multiplicity_v0_1 import fixture
from tests.test_arc_masked_reflection_v0_1 import fixture as reflection_fixture
from tests.test_arc_marker_projection_v0_1 import fixture as marker_fixture
from tests.test_arc_periodic_repair_v0_1 import fixture as periodic_fixture
from tests.test_arc_object_count_bar_v0_2 import fixture as count_fixture


class HybridV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = [periodic.teacher(h) for h in periodic.all_histograms()]

    def setUp(self):
        def config(name):
            return json.loads(Path("configs/" + name + ".json").read_text())
        v2 = hybrid.previous.previous.ModuleSet(
            self.table, config("arc_periodic_repair_v0_1")["hypotheses"],
            config("arc_marker_projection_v0_1"), config("arc_object_count_bar_v0_2"))
        v3 = hybrid.previous.ModuleSet(v2, config("arc_masked_reflection_v0_1"))
        self.module = hybrid.ModuleSet(v3, config("arc_shape_multiplicity_v0_1"))

    def test_five_families_preserved(self):
        groups = [
            ("multiplicity", [fixture(),fixture(7,1)]),
            ("reflection", [reflection_fixture(),reflection_fixture(3,8)]),
            ("marker", [marker_fixture(),marker_fixture(4,1)]),
            ("periodic", [periodic_fixture(),periodic_fixture(8,(2,3))]),
            ("counting", [count_fixture(),count_fixture(4,2),count_fixture(3,2)])]
        for name,pairs in groups:
            bundle = self.module.fit(pairs)
            self.assertIn(name,bundle)
            for pair in pairs:
                self.assertEqual(self.module.predict(pair["input"],bundle)[0],pair["output"])

    def test_new_family_cannot_override_old_family(self):
        bundle = {"reflection":{},"multiplicity":{}}
        with patch.object(self.module.previous,"predict",return_value=([[1]],None)):
            with patch.object(hybrid.multiplicity,"execute",return_value=([[2]],None)):
                self.assertEqual(self.module.predict([[9]],bundle),
                                 (None,"cross_module_prediction_disagreement"))
            with patch.object(hybrid.multiplicity,"execute",return_value=(None,"ambiguous")):
                self.assertEqual(self.module.predict([[9]],bundle),
                                 (None,"multiplicity_hypothesis_refused:ambiguous"))

    def test_old_refusal_cannot_be_overridden(self):
        with patch.object(self.module.previous,"predict",return_value=(None,"old_refusal")):
            with patch.object(hybrid.multiplicity,"execute") as inferred:
                self.assertEqual(self.module.predict([[9]],{"reflection":{},"multiplicity":{}}),
                                 (None,"old_refusal"))
                inferred.assert_not_called()

    def test_omitted_demonstration_isolated(self):
        pairs = [fixture(),fixture(7,1)]
        rows = [{"pairs":pairs,"source_indices":[1],"canonical_sha256":"fixture"}]
        with patch.object(self.module,"fit",wraps=self.module.fit) as observed:
            result = hybrid.previous.previous.base.evaluate(self.module,rows)
        for index,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[index] for pair in call.args[0]))
        self.assertEqual(result["all_omitted_demonstrations_exact_tasks"],1)

    def test_real_policy_ambiguity_is_not_overridden(self):
        bundle = self.module.fit([fixture(),fixture(7,1)])
        query = fixture()["input"]
        for r,c in ((1,7),(2,7),(2,8)):
            query[r][c] = 3
        output,reason = self.module.predict(query,bundle)
        self.assertIsNone(output)
        self.assertIn("disagreement",reason)

    def test_empty_unknown_and_hash_mismatch(self):
        self.assertEqual(self.module.predict([[0]],{}),(None,"no_fitted_module"))
        self.assertEqual(self.module.predict([[0]],{"unknown":{}}),(None,"unknown_module_family"))
        entry = {"path":"configs/arc_hybrid_module_set_v0_4.json","sha256":"0"*64}
        with self.assertRaisesRegex(RuntimeError,"Frozen component"):
            hybrid.check_components({"components":{"test":entry}})


if __name__ == "__main__":
    unittest.main()
