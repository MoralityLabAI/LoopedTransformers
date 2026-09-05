import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_periodic_repair_v0_1 as arc

CONFIG=json.loads(Path("configs/arc_periodic_repair_v0_1.json").read_text())


def fixture(size=6,missing=(1,1)):
    target=[[1+(r%2)*2+c%2 for c in range(size)] for r in range(size)]
    source=copy.deepcopy(target)
    source[missing[0]][missing[1]]=0
    return {"input":source,"output":target}


class PeriodicTests(unittest.TestCase):
    def test_input_only_repair_and_certificate(self):
        pair=fixture()
        result,reason=arc.infer_mask(pair["input"],0,CONFIG)
        self.assertIsNone(reason)
        self.assertEqual(result["output"],pair["output"])
        prediction,_=arc.execute(pair["input"],{"mask_colors":[0]},CONFIG)
        self.assertTrue(arc.verify_trace(pair["input"],prediction,CONFIG))

    def test_conflicting_periods_refuse(self):
        grid=[[1,0,1,0],[0,2,0,2],[1,0,1,0],[0,2,0,2]]
        prediction,reason=arc.infer_mask(grid,0,CONFIG)
        self.assertIsNone(prediction)
        self.assertEqual(reason,"period_prediction_disagreement")

    def test_insufficient_support_refuses(self):
        grid=[[1,2,1,2],[3,4,3,0],[1,2,1,2],[3,0,3,0]]
        prediction,reason=arc.infer_mask(grid,0,CONFIG)
        self.assertIsNone(prediction)
        self.assertEqual(reason,"no_supported_period")

    def test_absent_mask_and_unobserved_grid_refuse(self):
        self.assertEqual(arc.infer_mask([[1]*4 for _ in range(4)],0,CONFIG)[1],"mask_absent")
        self.assertIsNone(arc.infer_mask([[0]*4 for _ in range(4)],0,CONFIG)[0])

    def test_omitted_demo_selection_and_execution(self):
        pairs=[fixture(),fixture(8,(2,3))]
        result=arc.evaluate(pairs,CONFIG,lambda grid:grid)
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertFalse(result["baseline_all_demonstrations_exact"])

    def test_omitted_target_isolation(self):
        pairs=[fixture(),fixture(8,(2,3))]
        original=arc.fit
        with patch.object(arc,"fit",wraps=original) as observed:
            arc.evaluate(pairs,CONFIG,lambda grid:grid)
        for i,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(p is pairs[i] for p in call.args[0]))
        expected,_=arc.fit([pairs[0]],CONFIG)
        pairs[1]["output"][0][0]=9
        result=arc.evaluate(pairs,CONFIG,lambda grid:grid)
        self.assertEqual(result["omitted_demo_folds"][1]["rule"],expected)
        self.assertFalse(result["omitted_demo_folds"][1]["exact"])

    def test_input_is_not_mutated(self):
        pair=fixture()
        original=copy.deepcopy(pair)
        arc.infer_mask(pair["input"],0,CONFIG)
        self.assertEqual(pair,original)

    def test_corrupt_support_rejected(self):
        pair=fixture()
        prediction,_=arc.execute(pair["input"],{"mask_colors":[0]},CONFIG)
        prediction["mask_certificates"][0]["events"][0]["support_cells"]=[[1,1],[0,0]]
        with self.assertRaisesRegex(ValueError,"Invalid support"):
            arc.verify_trace(pair["input"],prediction,CONFIG)

    def test_repeated_write_rejected(self):
        pair=fixture()
        prediction,_=arc.execute(pair["input"],{"mask_colors":[0]},CONFIG)
        events=prediction["mask_certificates"][0]["events"]
        events.append(copy.deepcopy(events[0]))
        with self.assertRaisesRegex(ValueError,"repeated write"):
            arc.verify_trace(pair["input"],prediction,CONFIG)

    def test_mask_consensus_refuses_disagreement(self):
        outputs=[({"output":[[1]]},None),({"output":[[2]]},None)]
        with patch.object(arc,"infer_mask",side_effect=outputs):
            prediction,reason=arc.execute([[0]],{"mask_colors":[0,1]},CONFIG)
        self.assertIsNone(prediction)
        self.assertEqual(reason,"mask_prediction_disagreement")


if __name__ == "__main__":
    unittest.main()
