import sqlite3
import unittest

from cohort import public, select
from index import DDL, agreement, encode, ordered, symbolic_lookup, symbolic_scores
from search import Bucket, fingerprint
from verify import check_prefix
import numpy as np


def site(name, label, arg):
    return dict(caller=name, source="M", label=label, universes=0,
                args=[[arg], ["Bool"]], facts=[["Eq", arg], ["$sort"], ["$sort"]])


class FreshTests(unittest.TestCase):
    def test_priority_only_breaks_ties(self):
        for n in range(1, 9):
            v = symbolic_scores(n)
            for i, score in enumerate(v):
                self.assertEqual(score // 2, i.bit_count())
                self.assertEqual(score % 2, i & 1)
        names, masks = ["a", "b", "c", "d"], [2, 1, 6, 1]
        self.assertEqual(ordered(names, masks, symbolic_scores(2)), [2, 1, 3, 0])
        self.assertEqual(ordered(names, masks, symbolic_scores(2, prefer_result=False)), [2, 0, 1, 3])

    def test_scope_blind_index_and_fast_path(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(DDL)
        s = site("self", "b", "Nat")
        cards = {"b": [["Eq", "@0"], ["List"], ["Bool"]],
                 "a": [["Or"], ["$sort"], ["Bool"]],
                 "c": [["Or"], ["$sort"], ["$sort"]],
                 "self": s["facts"]}
        for name, template in cards.items():
            db.execute("INSERT INTO cards VALUES(0,2,?,?,?)", (name, "M."+name, encode(template)))
        q = public(s)
        self.assertEqual(list(symbolic_lookup(db, q, exclude_self="self")), ["c", "b", "a"])
        b = Bucket(db, 0, 2)
        self.assertEqual(list(b.masks(q)), [agreement(q, cards[k]) for k in b.names])
        for prefer in (True, False):
            scores = np.array([symbolic_scores(2, prefer_result=prefer)])
            order = b.orders(q, "self", scores)[0]
            self.assertEqual([b.names[i] for i in order],
                             list(symbolic_lookup(db, q, exclude_self="self", prefer_result=prefer)))

    def test_overlap_excluded_in_both_roles_and_by_shape(self):
        old = [site("old", "prior", "X")]
        pool = [site("fresh", "yes", "Y"), site("other", "prior", "A"),
                site("prior", "new", "B"), site("other", "old", "C"),
                site("other", "again", "X")]
        self.assertEqual(select(pool, old, ["M"], 1), pool[:1])
        with self.assertRaises(ValueError):
            select(pool + [site("duplicate", "yes", "Y")], old, ["M"], 2)

    def test_sampling_is_independent_of_scan_order(self):
        pool = [site(str(i), "target"+str(i), str(i)) for i in range(10)]
        self.assertEqual(select(pool, [], ["M"], 4), select(reversed(pool), [], ["M"], 4))

    def test_witness_cannot_skip_a_failed_candidate(self):
        names = ["a", "b", "c"]
        order = np.array([2, 0, 1])
        h = fingerprint(order)
        check_prefix(names, order, h, ["c", "a"], "a")
        for prefix in (["a"], ["c"], ["c", "b", "a"]):
            with self.assertRaises(ValueError):
                check_prefix(names, order, h, prefix, "a")
        with self.assertRaises(ValueError):
            check_prefix(names, order[::-1], h, ["c", "a"], "a")


if __name__ == "__main__":
    unittest.main()
