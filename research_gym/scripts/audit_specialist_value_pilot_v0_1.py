"""Bounded public-source contract audit; never reads task rows or checkpoints."""
from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import logging
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/specialist_value_pilot_preflight_v0_1.json"


class StubGame:
    def __init__(self, *args):
        pass


def load_classes(path: Path, namespace: dict) -> None:
    # Only frozen public class definitions are executed, not module entrypoints,
    # imports, logging configuration, CLI generators, or package initialization.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.ClassDef)],
        type_ignores=[],
    )
    exec(compile(classes, str(path), "exec"), namespace)


def audit() -> dict:
    started = time.monotonic()
    cpu_started = time.process_time()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    source_root = Path(cfg["sources"]["root"])
    regs = [json.loads((ROOT / p).read_text(encoding="utf-8"))
            for p in cfg["sources"]["registrations"]]
    paths, hashes = {}, {}
    for task in ("boolean_expressions", "web_of_lies", "mathador"):
        source = "game_of_24" if task == "mathador" else task
        reg = regs[1 if task == "web_of_lies" else 0]
        for kind in ("generator", "verifier"):
            name = source if kind == "generator" else source + "_verifier"
            path = source_root / source / "scripts" / (name + ".py")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            key = task + "_" + kind
            if actual != reg["source_receipts"][key + "_sha256"]:
                raise ValueError("Source hash mismatch: " + str(path))
            paths[key] = path
            hashes[key] = actual

    ns = dict(Game=StubGame, Verifier=object, Data=SimpleNamespace,
              List=List, Tuple=Tuple, Dict=Dict, Any=Any,
              random=random, re=re, itertools=itertools,
              logger=logging.getLogger("specialist-source-audit"))
    for kind in ("verifier", "generator"):
        for task in ("boolean_expressions", "web_of_lies", "mathador"):
            load_classes(paths[task + "_" + kind], ns)

    rows = []

    def check(name, observed, expected, classification="contract"):
        rows.append(dict(name=name, observed=observed, expected=expected,
                         reproduced=observed == expected,
                         classification=classification))

    boolean = ns["BooleanExpressionsVerifier"]()
    reference = SimpleNamespace(answer="A,C")
    check("boolean_case_order_duplicates", boolean.verify(reference, r"\boxed{c,A,A}"), True)
    check("boolean_missing_box", boolean.verify(reference, "A,C"), False)
    check("boolean_unbalanced_box", boolean.verify(reference, r"\boxed{A,C"), False)
    check("boolean_final_box_only",
          boolean.verify(reference, r"\boxed{B} then \boxed{A,C}"), True)
    evaluator = ns["BooleanExpressions"]()
    check("boolean_arithmetic_truthiness", bool(evaluator.evaluate_expression("2 + 3")), True)
    check("boolean_short_circuit", evaluator.evaluate_expression("True or (1 / 0)"), True)
    check("boolean_undefined_expression", evaluator.evaluate_expression("1 / 0"), None)

    def people_for(bits):
        people = [ns["Person"](i, "P" + str(i), "L" + str(i), bit)
                  for i, bit in enumerate(bits)]
        # Remove random name/location choice from this truth-conditions audit.
        for person in people:
            person.reference = lambda use_chinese=False, p=person: p.name
        return people

    simple_mismatches = []
    for speaker, target in itertools.product((False, True), repeat=2):
        sentence = ns["SimpleStatement"](0, 1).gen_real_statement(
            people_for((speaker, target)), False)
        content_truth = target if sentence.endswith("tells the truth.") else not target
        if content_truth != speaker:
            simple_mismatches.append([speaker, target, sentence])
    check("web_simple_truth_conditions", simple_mismatches, [])

    quantified_mismatches = []
    for bits in itertools.product((False, True), repeat=3):
        sentence = ns["AtLeastOneStatement"](0, [1, 2]).gen_real_statement(
            people_for(bits), False)
        content_truth = (any(bits[1:]) if sentence.endswith("the truth.")
                         else any(not b for b in bits[1:]))
        if content_truth != bits[0]:
            quantified_mismatches.append(dict(bits=list(bits), sentence=sentence))
    check("web_quantified_wording_mismatch_count", len(quantified_mismatches), 2,
          "demonstrated_source_discrepancy")
    web = ns["WebOfLiesVerifier"]()
    check("web_answer_order", web.verify(SimpleNamespace(answer="yes,no"), "yes,no"), True)
    check("web_wrong_answer_length", web.verify(SimpleNamespace(answer="yes,no"), "yes"), False)
    check("web_missing_answer", web.verify(SimpleNamespace(answer="yes"), ""), False)

    verifier = ns["GameOf24Verifier"]()

    def math_verify(numbers, operators, target, expression):
        data = SimpleNamespace(metadata=dict(numbers=numbers, operators=operators, result=target))
        return verifier.verify(data, "'''python\n".replace("'''", chr(96) * 3)
                               + expression + "\n" + chr(96) * 3)

    check("mathador_number_multiset", math_verify([2, 3], ["+"], 4, "2+2"), False)
    check("mathador_division_zero", math_verify([1, 0], ["/"], 0, "1/0"), False)
    check("mathador_undeclared_operator", math_verify([2, 3], ["+"], 6, "2*3"), False)
    check("mathador_grouped_solution",
          math_verify([3, 3, 8, 8], ["+", "-", "*", "/"], 24, "8/(3-8/3)"), True)
    game = ns["GameOf24"]()
    check("mathador_generator_misses_grouped_solution",
          len(game.find_all_solutions([3, 3, 8, 8], ["+", "-", "*", "/"])), 0,
          "demonstrated_source_discrepancy")
    check("mathador_exponent_accepted_as_multiply_characters",
          math_verify([2, 3], ["*"], 8, "2**3"), True,
          "demonstrated_source_discrepancy")
    check("mathador_floor_division_accepted_as_divide_characters",
          math_verify([5, 2], ["/"], 2, "5//2"), True,
          "demonstrated_source_discrepancy")

    elapsed = time.monotonic() - started
    if elapsed > cfg["audit"]["limits"]["wall_seconds"]:
        raise TimeoutError("Source audit exceeded registered time ceiling")
    return dict(
        schema="specialist-value-pilot-source-audit-result-v0.1",
        source_hashes=hashes,
        config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checks=rows, all_expected_observations_reproduced=all(r["reproduced"] for r in rows),
        quantified_wording_counterexamples=quantified_mismatches,
        unchanged_protocol_semantics_gate=False,
        status="STOP_UNCHANGED_PROTOCOL_SOURCE_DISCREPANCIES",
        resources=dict(wall_seconds=elapsed, cpu_seconds=time.process_time() - cpu_started,
                       training_cpu_seconds=0, model_calls=0, generated_corpus_rows=0,
                       paid_api_spend_usd=0),
        boundary="Constructed source-contract fixtures only; not official task/model evaluation.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["all_expected_observations_reproduced"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
