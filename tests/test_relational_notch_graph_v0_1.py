import copy
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import relational_notch_graph_v0_1 as subject
from research_gym.scripts import learned_notch_controller_v0_2 as prior
from tests.test_arc_notch_packing_v0_1 import fixture, two_notches


class ConstantModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x, edges, padding):
        return torch.full(x.shape[:2],self.value)


class RelationalGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = json.loads(Path("configs/relational_notch_controller_v0_1.json").read_text())
        _,cls.tc = subject.base.load_config()
        cls.program = {"host_color":2,"piece_color":5,"placed_color":1}

    def setUp(self):
        self.prob = subject.base.problem(fixture()["input"],self.program,self.tc)
        self.remaining = tuple(range(len(self.prob["pieces"])))
        self.graph = subject.encode(self.prob,self.remaining,0,self.config)

    def test_exact_registered_parameters_and_visits(self):
        tensors = []
        for policy,visits in zip(self.config["policies"],(2,1,2)):
            torch.manual_seed(457)
            model = subject.Controller(self.config,policy)
            self.assertEqual(sum(p.numel() for p in model.parameters()),31295)
            self.assertEqual(model.loops,visits)
            tensors.append(model.state_dict())
        for key in tensors[0]:
            self.assertTrue(torch.equal(tensors[0][key],tensors[1][key]))
            self.assertTrue(torch.equal(tensors[0][key],tensors[2][key]))
        with self.assertRaises(ValueError):
            subject.Controller(self.config,"bogus")

    def test_relation_semantics_and_feature_contract(self):
        g = self.graph
        self.assertEqual(g.features.shape[1],8)
        self.assertTrue(torch.equal(g.relations,g.relations.T))
        self.assertTrue(torch.equal(g.relations.diag(),torch.ones(len(g.features),dtype=torch.long)))
        for a,(i,j,p) in enumerate(g.entries):
            self.assertEqual(float(g.features[a,3]),self.prob["pieces"][i].area/64)
            self.assertEqual(float(g.features[a,5]),(p["bits"]&self.prob["holes"]).bit_count()/128)
            for b,(i2,j2,p2) in enumerate(g.entries[:a]):
                expected = 4 if i==i2 else 5 if p["bits"]&p2["bits"] else 0
                self.assertEqual(int(g.relations[a,b]),expected)
        for k,key in enumerate(g.metadata):
            self.assertEqual(int(g.features[k,:3].sum()),1)
            if key[0]=="hole":
                self.assertEqual(float(g.features[k,4]),int((g.relations[k]==3).sum())/256)

    def test_graph_assignment_agrees_with_literal_constraints(self):
        for grid in (fixture()["input"],two_notches(),two_notches(True)):
            prob = subject.base.problem(grid,self.program,self.tc)
            g = subject.encode(prob,tuple(range(len(prob["pieces"]))),0,self.config)
            by_piece = [[k for k,(i,j,p) in enumerate(g.entries) if i==piece]
                        for piece in range(len(prob["pieces"]))]
            for selected in itertools.product(*by_piece):
                occupied,valid = 0,True
                for k in selected:
                    bits = g.entries[k][2]["bits"]
                    valid = valid and not bool(bits&occupied)
                    occupied |= bits
                valid = valid and occupied&prob["holes"]==prob["holes"]
                self.assertEqual(subject.graph_assignment_valid(g,selected),valid)
            self.assertFalse(subject.graph_assignment_valid(g,[]))
            self.assertFalse(subject.graph_assignment_valid(g,[0,0]))
            self.assertFalse(subject.graph_assignment_valid(g,[len(g.features)]))

    def test_rotated_root_and_partial_state_bijections(self):
        first = self.graph.entries[0]
        for remaining,occupied in ((self.remaining,0),
                                   (tuple(i for i in self.remaining if i!=first[0]),first[2]["bits"])):
            g = subject.encode(self.prob,remaining,occupied,self.config)
            self.assertIsNotNone(g)
            for turns in (1,2,3):
                rotated,mapped,bits = subject.rotated_state(
                    self.prob,remaining,occupied,self.program,self.tc,turns)
                r = subject.encode(rotated,mapped,bits,self.config)
                order = subject.rotation_bijection(g,r,self.prob["height"],self.prob["width"],turns)
                self.assertEqual(len(order),len(g.features))

    def test_all_216_frozen_root_isomorphisms(self):
        _,tc,corpus,probs,_ = prior.prepared()
        checks = 0
        for case in corpus["cases"]:
            prob = probs[case["id"]]
            remaining = tuple(range(len(prob["pieces"])))
            g = subject.encode(prob,remaining,0,self.config)
            for turns in (1,2,3):
                rotated,mapped,bits = subject.rotated_state(prob,remaining,0,case["program"],tc,turns)
                r = subject.encode(rotated,mapped,bits,self.config)
                subject.rotation_bijection(g,r,prob["height"],prob["width"],turns)
                checks += 1
        self.assertEqual(checks,216)

    def test_node_permutation_rotation_and_padding_equivariance(self):
        torch.manual_seed(11)
        g = self.graph
        permutation = torch.randperm(len(g.features))
        rotated,remaining,occupied = subject.rotated_state(
            self.prob,self.remaining,0,self.program,self.tc,1)
        r = subject.encode(rotated,remaining,occupied,self.config)
        order = subject.rotation_bijection(g,r,self.prob["height"],self.prob["width"],1)
        for policy in self.config["policies"]:
            model = subject.Controller(self.config,policy).eval()
            original = subject.scores(model,g)
            with torch.no_grad():
                permuted = model(g.features[permutation][None],
                                 g.relations[permutation][:,permutation][None],
                                 torch.zeros((1,len(permutation)),dtype=torch.bool))[0]
            torch.testing.assert_close(original[permutation],permuted,atol=1e-5,rtol=0)
            torch.testing.assert_close(original,subject.scores(model,r)[order],atol=1e-5,rtol=0)
            # Extra padded keys have arbitrary large values; real nodes cannot attend to them.
            n = len(g.features)
            x = torch.randn((1,n+7,8))*100
            edges = torch.randint(0,6,(1,n+7,n+7))
            x[0,:n],edges[0,:n,:n] = g.features,g.relations
            padding = torch.arange(n+7)[None]>=n
            with torch.no_grad():
                padded = model(x,edges,padding)[0,:n]
            torch.testing.assert_close(original,padded,atol=1e-5,rtol=0)

    def test_relation_mask_control_really_masks_all_edges(self):
        torch.manual_seed(17)
        model = subject.Controller(self.config,"relation_masked_graph").eval()
        altered = copy.deepcopy(self.graph)
        altered.relations = torch.randint(0,6,altered.relations.shape)
        self.assertTrue(torch.equal(subject.scores(model,self.graph),subject.scores(model,altered)))
        model = subject.Controller(self.config,"tied_graph").eval()
        self.assertGreater(float((subject.scores(model,self.graph)-subject.scores(model,altered)).abs().max()),1e-6)

    def test_colors_do_not_enter_network(self):
        recolored = [[7 if x==2 else 3 if x==5 else x for x in row] for row in self.prob["grid"]]
        prob = subject.base.problem(recolored,{"host_color":7,"piece_color":3,"placed_color":8},self.tc)
        graph = subject.encode(prob,self.remaining,0,self.config)
        self.assertTrue(torch.equal(graph.features,self.graph.features))
        self.assertTrue(torch.equal(graph.relations,self.graph.relations))

    def test_caps_and_no_legal_state_refuse(self):
        self.assertIsNone(subject.encode(self.prob,(),0,self.config))
        for key in self.config["graph"]:
            if key.startswith("maximum_"):
                config = copy.deepcopy(self.config)
                config["graph"][key] = 0
                with self.assertRaises(subject.teacher.base.Unsupported):
                    subject.encode(self.prob,self.remaining,0,config)

    def test_label_mapping_and_batch_do_not_mutate_graphs(self):
        _,tc,corpus,probs,_ = prior.prepared()
        counts = {0:0,1:0}
        total = 0
        for case in corpus["cases"]:
            for state in corpus["states"][case["id"]]:
                before = subject.base.digest(state)
                graph,y = subject.labelled_graph(probs[case["id"]],state,self.config)
                expected = [label for _,label in state["labels"]]
                self.assertEqual(y[y>=0].tolist(),expected)
                self.assertEqual(before,subject.base.digest(state))
                if case["split"]=="train":
                    total += 1
                    for label in expected:
                        counts[label] += 1
        self.assertEqual((total,counts),(190,{0:1151,1:97}))
        g = self.graph
        y = torch.full((len(g.features),),-1.0)
        x,e,p,t = subject.batch([(g,y)])
        x.zero_()
        e.zero_()
        self.assertGreater(float(g.features.sum()),0)
        self.assertGreater(int(g.relations.sum()),0)

    def test_runtime_no_search_no_assignment_veto_and_literal_greedy(self):
        with patch.object(subject.base,"Oracle",side_effect=AssertionError("No search")), \
             patch.object(subject.teacher,"search",side_effect=AssertionError("No search")), \
             patch.object(subject,"graph_assignment_valid",side_effect=AssertionError("No repair")):
            got = subject.rollout(self.prob,self.program,self.tc,self.config,ConstantModel(1.0))
            raw_config,_ = subject.base.load_config()
            expected = subject.base.rollout(self.prob,self.program,self.tc,raw_config)
        self.assertEqual(got,expected)

    def test_negative_logits_refuse_before_placement(self):
        got = subject.rollout(self.prob,self.program,self.tc,self.config,ConstantModel(-1.0))
        self.assertEqual(got,{"prediction":None,"reason":"model_refused","decisions":[]})


if __name__=="__main__":
    unittest.main()

