import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_hybrid_module_set_v0_1 as hybrid
from research_gym.scripts import learned_periodic_cell_v0_1 as periodic
from tests.test_arc_marker_projection_v0_1 import fixture as marker_fixture
from tests.test_arc_periodic_repair_v0_1 import fixture as periodic_fixture


class HybridTests(unittest.TestCase):
    def setUp(self):
        marker_config=json.loads(Path("configs/arc_marker_projection_v0_1.json").read_text())
        hypotheses=json.loads(Path("configs/arc_periodic_repair_v0_1.json").read_text())["hypotheses"]
        table=[periodic.teacher(h) for h in periodic.all_histograms()]
        self.module=hybrid.ModuleSet(table,hypotheses,marker_config)

    def test_both_families_are_learned_from_demonstrations(self):
        for family,pair in [("marker",marker_fixture()),("periodic",periodic_fixture())]:
            bundle=self.module.fit([pair])
            self.assertIn(family,bundle)
            self.assertEqual(self.module.predict(pair["input"],bundle)[0],pair["output"])

    def test_disagreement_never_selects_a_family(self):
        bundle={"periodic":{"mask_colors":[0]},"marker":{"test":True}}
        with patch.object(self.module,"periodic_predict",return_value=[[1]]), patch.object(hybrid.marker,"execute",return_value=([[2]],None)):
            output,reason=self.module.predict([[0]],bundle)
        self.assertIsNone(output)
        self.assertEqual(reason,"cross_module_prediction_disagreement")

    def test_one_retained_hypothesis_refusal_refuses_overall(self):
        bundle={"periodic":{"mask_colors":[0]},"marker":{"test":True}}
        with patch.object(self.module,"periodic_predict",return_value=[[1]]), patch.object(hybrid.marker,"execute",return_value=(None,"ambiguous")):
            output,reason=self.module.predict([[0]],bundle)
        self.assertIsNone(output)
        self.assertEqual(reason,"marker_hypothesis_refused:ambiguous")

    def test_input_cache_does_not_expose_mutable_state(self):
        pair=periodic_fixture()
        output=self.module.periodic_predict(pair["input"],0)
        output[0][0]=9
        self.assertEqual(self.module.periodic_predict(pair["input"],0),pair["output"])

    def test_no_target_in_cache_or_prediction_signature(self):
        pair=periodic_fixture()
        self.module.fit([pair])
        self.assertTrue(all(len(key)==2 and isinstance(key[1],int) for key in self.module._input_cache))
        changed={"input":pair["input"],"output":[[9]]}
        self.assertNotIn("periodic",self.module.fit([changed]))

    def test_omitted_pair_is_excluded_from_fitting(self):
        pairs=[marker_fixture(),marker_fixture(4,1)]
        rows=[{"pairs":pairs,"source_indices":[1],"canonical_sha256":"fixture"}]
        original=self.module.fit
        with patch.object(self.module,"fit",wraps=original) as observed:
            result=hybrid.evaluate(self.module,rows)
        for i,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[i] for pair in call.args[0]))
        self.assertEqual(result["all_omitted_demonstrations_exact_tasks"],1)

    def test_empty_training_or_bundle_refuses(self):
        self.assertEqual(self.module.fit([]),{})
        self.assertEqual(self.module.predict([[0]],{})[1],"no_fitted_module")


if __name__=="__main__":
    unittest.main()
