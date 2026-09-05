import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_hybrid_module_set_v0_2 as hybrid
from research_gym.scripts import learned_periodic_cell_v0_1 as periodic
from tests.test_arc_marker_projection_v0_1 import fixture as marker_fixture
from tests.test_arc_periodic_repair_v0_1 import fixture as periodic_fixture
from tests.test_arc_object_count_bar_v0_2 import fixture as count_fixture


class HybridV2Tests(unittest.TestCase):
    def setUp(self):
        marker_config=json.loads(Path("configs/arc_marker_projection_v0_1.json").read_text())
        hypotheses=json.loads(Path("configs/arc_periodic_repair_v0_1.json").read_text())["hypotheses"]
        count_config=json.loads(Path("configs/arc_object_count_bar_v0_2.json").read_text())
        table=[periodic.teacher(h) for h in periodic.all_histograms()]
        self.module=hybrid.ModuleSet(table,hypotheses,marker_config,count_config)

    def test_all_three_families_fit_and_predict(self):
        sets=[("marker",[marker_fixture(),marker_fixture(4,1)]),
              ("periodic",[periodic_fixture(),periodic_fixture(8,(2,3))]),
              ("counting",[count_fixture(),count_fixture(4,2),count_fixture(3,2)])]
        for family,pairs in sets:
            bundle=self.module.fit(pairs)
            self.assertIn(family,bundle)
            for pair in pairs:
                self.assertEqual(self.module.predict(pair["input"],bundle)[0],pair["output"])

    def test_counting_disagreement_cannot_override_old_family(self):
        bundle={"periodic":{"mask_colors":[0]},"counting":{"programs":[{}]}}
        with patch.object(self.module,"periodic_predict",return_value=[[1]]), patch.object(hybrid.counting,"execute",return_value=([[2]],None)):
            output,reason=self.module.predict([[0]],bundle)
        self.assertIsNone(output)
        self.assertEqual(reason,"cross_module_prediction_disagreement")

    def test_counting_refusal_refuses_joint_prediction(self):
        bundle={"periodic":{"mask_colors":[0]},"counting":{"programs":[{}]}}
        with patch.object(self.module,"periodic_predict",return_value=[[1]]), patch.object(hybrid.counting,"execute",return_value=(None,"overflow")):
            output,reason=self.module.predict([[0]],bundle)
        self.assertIsNone(output)
        self.assertEqual(reason,"counting_hypothesis_refused:overflow")

    def test_omitted_count_demo_isolation(self):
        pairs=[count_fixture(),count_fixture(4,2),count_fixture(3,2)]
        rows=[{"pairs":pairs,"source_indices":[1],"canonical_sha256":"fixture"}]
        original=self.module.fit
        with patch.object(self.module,"fit",wraps=original) as observed:
            result=hybrid.base.evaluate(self.module,rows)
        for i,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(p is pairs[i] for p in call.args[0]))
        self.assertEqual(result["all_omitted_demonstrations_exact_tasks"],1)


if __name__=="__main__":
    unittest.main()
