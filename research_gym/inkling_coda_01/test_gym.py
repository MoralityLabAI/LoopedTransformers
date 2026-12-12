import copy
import unittest

from gym import ALPHABET, ARMS, audit_archive, digest, generate, score, validate_oracle
from readout_report import report


def distribution(target):
    # Ten digit probabilities plus unspecified remaining vocabulary mass.
    return {k:-0.2 if k==target else -8.0 for k in ALPHABET}


def physical_rows(public, oracle):
    result=[]
    for root in oracle["roots"]:
        rid=root["root_id"]; a=root["cases"]["recipient"]; b=root["cases"]["donor"]
        for arm in ARMS:
            target=b if arm in ("donor","candidate") else a
            result.append({"root_id":rid,"case_id":rid+("/donor" if arm=="donor" else "/recipient"),
                "arm":arm,"status":"ok","visit":41,"public_sha256":digest(public),
                "latent_logp":distribution(target["intermediate"]),
                "coda_logp":distribution(target["intermediate"]),
                "native_logp":distribution(target["final"]),
                "native_greedy_digit":target["final"],
                "delivered_l2":1.0 if arm in ("candidate","random_a","random_b") else 0.0,
                "prewrite_max_abs":0.0,"clean_sham_max_abs":0.0,
                "model_id":"synthetic","runtime_id":"fixture","tokenizer_sha256":"fixture",
                "candidate_sha256":"fixture","recipient_ids_sha256":rid})
    return result


class GymTests(unittest.TestCase):
    def test_generation(self):
        a,b=generate(817,12,"dev")
        self.assertEqual((a,b),generate(817,12,"dev"))
        validate_oracle(a,b)
        self.assertEqual(len({x["root_id"] for x in a["roots"]}),12)
        self.assertTrue(all("final" not in c and "intermediate" not in c for r in a["roots"] for c in r["cases"].values()))
        with self.assertRaises(ValueError):
            generate(817,2,"confirmation")

    def test_oracle_mutation(self):
        a,b=generate(817,2,"dev")
        b["roots"][0]["cases"]["recipient"]["final"]="not a digit"
        with self.assertRaises(ValueError):
            validate_oracle(a,b)

    def test_archive(self):
        rows=[{"id":"one","family":"x","statuses":{"reference":"fail","hybrid":"pass","ablation":"pass"},
               "differences":{"hybrid_vs_ablation":0,"ablation_vs_reference":1,"hybrid_vs_reference":1}}]
        r=audit_archive(rows)
        self.assertEqual(r["counts"],{"reference":0,"hybrid":1,"ablation":1})
        self.assertEqual(r["verdict"],"NO_INCREMENTAL_GAIN_IN_ARCHIVE")
        self.assertFalse(r["confirmation_authorized"])
        with self.assertRaises(ValueError):
            audit_archive(rows+rows)
        rows[0]["differences"]["hybrid_vs_ablation"]=1
        with self.assertRaises(ValueError):
            audit_archive(rows)

    def test_causal_score(self):
        a,b=generate(7,8,"dev")
        rows=physical_rows(a,b)
        r=score(a,b,rows)
        self.assertEqual(r["n_eligible"],8)
        self.assertEqual(r["native_itt"]["mean"],1)
        self.assertEqual(len(r["planner_input"]["pilot"]),8)
        self.assertFalse(r["planner_input"]["heldout_sealed"])
        self.assertFalse(r["confirmation_authorized"])

    def test_delivery_failure_and_missing(self):
        a,b=generate(7,3,"dev")
        rows=physical_rows(a,b)
        next(r for r in rows if r["arm"]=="candidate")["delivered_l2"]=1.02
        rows.pop()
        r=score(a,b,rows)
        self.assertEqual(r["n_eligible"],1)
        self.assertAlmostEqual(r["native_itt"]["mean"],1/3)
        self.assertNotIn("planner_input",r)
        self.assertEqual(r["verdict"],"REPAIR_DELIVERY_OR_MISSING_PANELS")

    def test_zero_parity_and_greedy(self):
        a,b=generate(7,2,"dev")
        rows=physical_rows(a,b)
        next(r for r in rows if r["arm"]=="zero")["native_greedy_digit"]=None
        r=score(a,b,rows)
        self.assertEqual(r["n_eligible"],1)

    def test_readout(self):
        a,b=generate(7,2,"dev")
        rows=[]
        for root in b["roots"]:
            for role,c in root["cases"].items():
                it=c["intermediate"]; ft=c["final"]
                wrong=str((int(it)+1)%10)
                tokens=dict(zip(ALPHABET,range(10,20)))
                row={"public_sha256":digest(a),"root_id":root["root_id"],
                     "case_id":c["case_id"],"role":role,"model_id":"synthetic",
                     "tokenizer_revision":"fixture","source_sha256":"fixture","visits":[41],
                     "digit_ids":tokens,"native_logp":distribution(ft),
                     "native_greedy_token_id":tokens[ft],"native_greedy_tied":False,"native_greedy_digit":ft,
                     "readouts":[{"visit":41,"logit_logp":distribution(wrong),
                         "coda_logp":distribution(it),"blend_logp":distribution(it),
                         "logit_top10":list(range(20,30)),
                         "coda_top10":list(range(10,20)),"blend_top10":list(range(10,20))}]}
                rows.append(row)
        r=report(a,b,rows)
        self.assertEqual(r["n_complete_roots"],2)
        self.assertEqual(r["native_final_exact"],4)
        self.assertEqual(r["effects_complete_root_descriptive"]["41/coda_vs_logit/top10"]["mean"],1)
        bad=copy.deepcopy(rows)
        bad[0]["native_greedy_digit"]=None
        with self.assertRaises(ValueError):
            report(a,b,bad)


if __name__=="__main__":
    unittest.main()
