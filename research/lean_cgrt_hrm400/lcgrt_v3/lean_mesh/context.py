"""Keep theorem bodies on the training side of the interface."""

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from lcgrt_v3.arm3c_twingold_v4 import data_dag as dag
from lcgrt_v3.leandojo_gym import resolutions_slice as rs
from lcgrt_v3.leandojo_gym.bridge import SealGuard

SLICE = Path(rs.__file__).with_name("resolutions_leaf_slice.json")
IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9']*")


@dataclass(frozen=True)
class Problem:
    key: str
    module: str
    name: str
    line: int
    path: str
    namespace: str
    prefix: str
    imports: tuple[str, ...]

    @classmethod
    def from_task(cls, t):
        SealGuard().assert_allowed_task(t.full_name, t.rel_path, t.split)
        if t.split not in {"dev_train", "dev_val"} or not t.prefix_code.rstrip().endswith(":= by"):
            raise ValueError("Expected a development theorem ending at its proof boundary")
        return cls(
            t.task_id, t.module, t.decl_name, t.line, t.rel_path, t.namespace, t.prefix_code, t.imports
        )

    @property
    def header(self):
        return "\n".join(self.prefix.splitlines()[self.line - 1 :])


def problems():
    return [Problem.from_task(t) for t in rs.load_resolutions_leaf_slice(SLICE, split="dev_val")]


@lru_cache(maxsize=128)
def declarations(problem):
    # Slice BEFORE parsing. The target, following declarations and their proofs cannot enter the pool.
    text = "\n".join(problem.prefix.splitlines()[: problem.line - 1])
    items = []
    for d in dag._parse_module_decls(problem.module, text, 0):
        if d.line >= problem.line or d.short_name == problem.name.split(".")[-1]:
            continue
        header = d.header_text.split(":=", 1)[0].split("/-", 1)[0].split("--", 1)[0].strip()
        if not header or d.kind not in ("def", "abbrev", "lemma", "theorem", "structure"):
            continue
        items.append(
            replace(
                d,
                header_text=header,
                body_tokens=set(),
                subwords=set(dag._subword_tokens(header)),
                hash_vec=dag._signed_hash_vec(header),
            )
        )
    return tuple(items)


def make_graph(problem, target, variables, history):
    used = {name: i for i, t in enumerate(history) for name in IDENT.findall(t)}
    priors = declarations(problem)
    graph = dag.build_live_pantograph_graph(
        goal_target=target,
        goal_vars=variables,
        infile_decls=priors,
        cross_decls=[],
        prev_tactics=history,
        used_at_step=used,
        tried_err_names=set(),
        dag_layer=0,
        line_num=problem.line,
        corpus_name="resolutions",
        step_idx=len(history),
    )
    lookup = {d.line: d for d in priors}
    var_types = dict(variables)
    entries = {}
    for i in np.flatnonzero(graph["cand_mask"]):
        name = graph["cand_names"][i]
        src = int(graph["cand_source"][i])
        if src == dag.CAND_SRC_HYP:
            text, where = var_types[name], "local"
        elif src == dag.CAND_SRC_INFILE:
            d = lookup[graph["cand_lines"][i]]
            text, where = d.header_text, f"{problem.module}:{d.line}"
        else:
            text, where = name, "Mathlib candidate"
        entries[int(i)] = {"name": name, "signature": " ".join(text.split())[:320], "source": where}
    graph["entries"] = entries
    return graph


def examples(split):
    """Teacher-forced labels for the next tactic and explicitly named premises."""
    if split not in {"dev_train", "dev_val"}:
        raise ValueError(split)
    for task in rs.load_resolutions_leaf_slice(SLICE, split=split):
        p = Problem.from_task(task)
        _, binders = dag._extract_theorem_header_and_binders(p.header, p.name)
        history = []
        for tactic in task.ground_truth_tactics:
            variables = list(dict(binders + dag._extract_step_introduced_hyps(history)).items())
            graph = make_graph(p, p.header, variables, history)
            ids = set(IDENT.findall(tactic))
            labels = np.array([bool(n and n.split(".")[-1] in ids) for n in graph["cand_names"]])
            yield p, graph, dag.classify_tactic_family(tactic), labels
            history.append(tactic)
