import unittest
from research_gym.scripts import audit_learned_notch_controller_v0_1 as subject
from tests.test_arc_notch_packing_v0_1 import fixture


class CoverageTests(unittest.TestCase):
    def test_root_only_vs_complete_path(self):
        config,tc = subject.cell.load_config()
        program = {"host_color":2,"piece_color":5,"placed_color":1}
        prob = subject.cell.problem(fixture()["input"],program,tc)
        certificate = subject.cell.Oracle(prob,100000).assignment()
        root = {"remaining":list(range(len(prob["pieces"]))),"occupied":0}
        steps = subject.path_coverage(prob,certificate,[root])
        self.assertEqual(sum(s["state_present_in_sampled_corpus"] for s in steps),1)
        complete = subject.path_coverage(prob,certificate,steps)
        self.assertTrue(all(s["state_present_in_sampled_corpus"] for s in complete))
        self.assertEqual(len(steps),len(prob["pieces"]))


if __name__ == "__main__":
    unittest.main()

