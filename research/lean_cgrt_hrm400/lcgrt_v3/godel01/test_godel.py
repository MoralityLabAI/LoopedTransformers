import unittest
from types import SimpleNamespace
from decision import charge
from bind_probe import pair
from finite import search, success
from replay import IDS, classify, context, environment, parse_axioms, programs, render, tasks


def state(goal, yes):
    return dict(goal=goal, attempts={k:dict(status="certified" if k in yes else "reject")
                                     for k in IDS})


class TestBound(unittest.TestCase):
    def test_binding_support(self):
        eligible = [t["task_id"] for _,d,t,_ in tasks() if pair(*context(d,t))]
        self.assertEqual(len(eligible),1)

    def test_accounting(self):
        rows={"a":{"wall":5,"status":"reject"},"b":{"wall":7,"status":"certified"}}
        plan=(["a","b"],1)
        r=charge(plan,rows,2,12)
        self.assertEqual((r["calls"],r["correct"],r["wall"],r["censored"]),(2,0,12,True))
        self.assertEqual(charge(plan,rows,2,13)["correct"],1)
        self.assertEqual(charge(plan,rows,1,13)["correct"],0)

    def test_ambiguous(self):
        line = "'P.godelProbe' does not depend on any axioms\n"
        self.assertEqual(parse_axioms(line, "godelProbe"), [])
        for out in [line*2, "", "'Other' does not depend on any axioms",
                    "'P.godelProbe' depends on axioms: [sorryAx]",
                    "'P.godelProbe' depends on axioms: [propext,\n malicious]"]:
            with self.assertRaises(ValueError):
                parse_axioms(out, "godelProbe")

    def test_forbidden(self):
        for x in ["sorry", "native_decide", "exact foo\n#eval bar", "set_option pp.all true"]:
            with self.assertRaises(ValueError):
                render("", ": False", x)

    def test_context(self):
        n = 0
        for name, d, t, _ in tasks():
            n += 1
            pre, goal = context(d, t)
            env = environment(d, t)
            self.assertNotIn(t["module"], env)
            self.assertNotIn(t["decl_name"], goal)
            scope = "\n".join([*env.values(), pre])
            a = programs(goal, scope)
            self.assertEqual(tuple(a), IDS)
            for v in a.values():
                src = render(pre, goal, v)
                self.assertIn("#print axioms godelProbe", src)
            # Replace the proof and *all* later lines. No input can change.
            p = t["rel_path"]
            mutated = dict(d, module_sources={p:"\n".join(
                d["module_sources"][p].splitlines()[:t["prefix_end_line"]]+["sorry", "#eval 42"])})
            self.assertEqual(context(mutated, t), (pre,goal))
            with self.assertRaises(AssertionError):
                context(d,dict(t,split="test_file"))
        self.assertEqual(n, 22)

    def test_partial(self):
        x = state(": P = Q", ["simp"])
        x["attempts"]["ring"]["status"] = "timeout"
        self.assertIsNone(success(x))
        self.assertFalse(search({"x":x,"y":state(": P = R",["apply"])})["witnesses"])

    def test_table(self):
        a,b,c = [state(x,[y]) for x,y in [(": P = Q","simp"),(": P = 1","ring"),(": P = Q","apply")]]
        r = search({"a":a,"b":b})
        self.assertEqual(len(r["minimum_in_dictionary"]),1)
        self.assertEqual(sum(s["restore"]["solved"] for s in r["intervention"].values()),2)
        self.assertIsNone(search({"a":a,"c":c})["minimum_in_dictionary"])

    def test_no_common_action(self):
        # Three pairwise-intersecting sets can still defeat one deterministic decision.
        r = search({i:state(": P = Q", s) for i,s in zip("abc", [
            ["simp","apply"],["apply","ring"],["ring","simp"]])})
        self.assertFalse(r["witnesses"])
        self.assertIsNone(r["minimum_in_dictionary"])

    def test_crash(self):
        src="import Init\ntheorem godelProbe : False := by\n  rfl"
        row = SimpleNamespace(returncode=1, stdout="Check.lean:2:32: error: unsolved goals\n")
        self.assertEqual(classify(row,src)[0],"reject")
        row.stdout="Check.lean:2:13: error: malformed declaration\n"
        self.assertEqual(classify(row,src)[0],"unknown")
        for text in ["invalid", "Check.lean:1:1: error: broken prefix",
                     "Check.lean:3:2: error: timeout"]:
            self.assertEqual(classify(SimpleNamespace(returncode=1, stdout=text),
                                      "import Init\ntheorem godelProbe : False := by\n  rfl")[0], "unknown")


if __name__ == "__main__":
    unittest.main()
