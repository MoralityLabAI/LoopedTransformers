#!/usr/bin/env python3
"""OLR-09 static source audit. No repository code is executed; files are parsed only.

Each check prints the evidence lines it matched, so a reader can confirm them against the
pinned blobs. Exit status is non-zero if any assertion fails.

Usage:  python3 -I e_static_audit.py <checkout>/research/lean_cgrt_hrm400
        (a checkout of PR 318, commit a8f88501 or 673f71f2; the audited blobs are identical)
"""
from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path

EXPECTED_BLOBS = {  # git blob ids at 9612b6fa (registration), a8f88501 (results) and 673f71f2 (PR head)
    "olr08b/models.py": "c2f4f4ae534e",
    "olr08b/bpd_frontier.py": "e10bb8f02246",
    "olr08b/allocator.py": "8aa0f79c5c1c",
    "olr08b/mms_cache.py": "31d09bab9b05",
    "olr08b/run08b.py": "93fa95a32669",
    "olr08b/spent_bpd_mms_bench.py": "6ab878dad4c4",
    "olr08/run08.py": "5bcf3a518eeb",
    "olr08/search08.py": "2268c90bfa13",
    "olr08/lean/Session.lean": "b39715fe936a",
}

FAILS = 0


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check(name: str, ok: bool, evidence: str = "") -> None:
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if evidence:
        for line in evidence.splitlines():
            print(f"         {line}")
    if not ok:
        FAILS += 1


def grep(src: str, pattern: str) -> list[tuple[int, str]]:
    rx = re.compile(pattern)
    return [(i + 1, l.rstrip()) for i, l in enumerate(src.splitlines()) if rx.search(l)]


def show(hits: list[tuple[int, str]], rel: str) -> str:
    return "\n".join(f"{rel}:{n}: {l.strip()}" for n, l in hits)


def func_src(tree: ast.AST, src: str, name: str, cls: str | None = None) -> tuple[str, int]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and cls and node.name == cls:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == name:
                    return ast.get_source_segment(src, sub) or "", sub.lineno
        if isinstance(node, ast.FunctionDef) and node.name == name and cls is None:
            return ast.get_source_segment(src, node) or "", node.lineno
    raise KeyError(name)


def main() -> None:
    root = Path(sys.argv[1])
    src: dict[str, str] = {}
    print("== 0. Blob identity")
    for rel, want in EXPECTED_BLOBS.items():
        data = (root / rel).read_bytes()
        got = blob_id(data)[:12]
        check(f"{rel} blob {got}", got == want, "" if got == want else f"expected {want}")
        src[rel] = data.decode("utf-8")

    models, bpd, alloc = src["olr08b/models.py"], src["olr08b/bpd_frontier.py"], src["olr08b/allocator.py"]
    mms, bench, session = src["olr08b/mms_cache.py"], src["olr08b/spent_bpd_mms_bench.py"], src["olr08/lean/Session.lean"]
    t_models, t_alloc = ast.parse(models), ast.parse(alloc)

    print("\n== 1. E-1  The frontier cell is never trained")
    calls = []
    for rel in ("olr08b/models.py", "olr08b/allocator.py", "olr08b/run08b.py", "olr08b/spent_bpd_mms_bench.py", "olr08b/bpd_frontier.py"):
        for n, l in grep(src[rel], r"update_frontier_state\("):
            if "def update_frontier_state" not in l:
                calls.append((rel, n, l.strip()))
    check(
        "update_frontier_state has exactly one call site, in allocator.FrontierQueue.step under torch.no_grad",
        len(calls) == 1 and calls[0][0] == "olr08b/allocator.py",
        "\n".join(f"{r}:{n}: {l}" for r, n, l in calls),
    )
    fit, fit_line = func_src(t_models, models, "fit_utility_model")
    check(
        "fit_utility_model never passes frontier_state and never calls update_frontier_state",
        "frontier_state" not in fit and "update_frontier_state" not in fit,
        f"olr08b/models.py:{fit_line}: def fit_utility_model  (body has {fit.count('forward_full(')} forward_full calls, 0 with frontier_state)",
    )
    fc_refs = grep(models, r"frontier_cell")
    check(
        "self.frontier_cell is referenced only in __init__ and update_frontier_state",
        all(("nn.Linear" in l) or ("self.frontier_cell(inp)" in l) or l.strip().startswith(("-", "#", '"')) or "Recurrent frontier" in l for _, l in fc_refs),
        show(fc_refs, "olr08b/models.py"),
    )

    print("\n== 2. E-2  Receipt, budget and memory conditioning is constant during training")
    hits = grep(src["olr08b/run08b.py"], r"tracker\.global_cond16\(d \* 15|tracker = ReceiptTracker|build_packet\(g, l_resp")
    check(
        "training frames use a fresh tracker, synthetic budgets d*15 / d*30 / d*5e6, and no mem_features",
        len(hits) == 3 and "mem_features" not in hits[-1][1],
        show(hits, "olr08b/run08b.py"),
    )

    print("\n== 3. E-3  The frontier update takes the most recently expanded menu's summary")
    assigns = grep(alloc, r"self\.last_state_summary\s*=")
    uses = grep(alloc, r"self\.frontier_state, self\.last_state_summary, step_vec")
    expand_src, expand_line = func_src(t_alloc, alloc, "expand", "FrontierQueue")
    check(
        "last_state_summary is written in __init__ and expand only, and read in step",
        len(assigns) == 2 and len(uses) == 1 and "self.last_state_summary = out[\"state_summary\"].detach()" in expand_src,
        show(assigns + uses, "olr08b/allocator.py"),
    )
    summ = grep(models, r"state_summary = act_h\.mean\(dim=0\)")
    check("state_summary is the mean over every action of the menu, not the executed action", len(summ) == 1, show(summ, "olr08b/models.py"))

    print("\n== 4. E-4  direct_mlp keeps three tied cell updates")
    fwd, fwd_line = func_src(t_models, models, "forward_full", "UtilityPredictor")
    loop = grep(models, r"for _ in range\(3\):|h = self\.norm\(h \+ self\.cell\(|up = up \* float\(self\.arm != \"direct_mlp\"\)|down = down \* float")
    check(
        "the 3-pass loop applies self.cell for every arm; direct_mlp only zeroes the messages",
        len(loop) == 4,
        show(loop, "olr08b/models.py"),
    )

    print("\n== 5. E-5  recurrent_bpd replaces the direct frontier-state input")
    br = grep(models, r"ex = ex \+ F\.gelu\(self\.bpd_proj\(bpd_feat\)\)|elif self\.arm != \"direct_mlp\":|ex = ex \+ z\.unsqueeze\(0\)")
    check("BPD features are added INSTEAD OF z, in an if/elif", len(br) == 3, show(br, "olr08b/models.py"))

    print("\n== 6. D-3  Action nodes are never edge sources, so the `up` site never receives an action-node state")
    appends = grep(models, r"edges\.append\(\(")
    ok = len(appends) == 3 and all(re.search(r"edges\.append\(\((target|a|lemroot\[arg\]), ix, ", l) for _, l in appends)
    check("every action edge is (source, ix, role): ix is always the second slot", ok, show(appends, "olr08b/models.py"))
    msg = grep(models, r"c, b, r = e\.T|self\.up\(h\[c\]\)|self\.down\(h\[b\]\)")
    check("`up` is applied to h[c] (first slot), `down` to h[b] (second slot)", len(msg) == 3, show(msg, "olr08b/models.py"))
    pin = grep(models, r"pass_inputs\[\"up\"\]\.append\(h_act\)|pass_inputs\[\"down\"\]\.append\(h_act\)|pass_action_states\.append\(h\[act\]\)")
    check("the recorded `site inputs` for up AND down are the same post-pass action-node states", len(pin) == 3, show(pin, "olr08b/models.py"))
    sub = grep(bpd, r"xs = \[x\[:128\] for x in xs\]")
    check("the learned fit keeps the first 128 rows per pass", len(sub) == 1, show(sub, "olr08b/bpd_frontier.py"))

    print("\n== 7. D-4/D-5  Zero-padded frontier proxy and mislabelled feature 15")
    pad = grep(bpd, r"pad = torch\.zeros|fs_in = torch\.cat\(\[fs, pad\]|out\[:, 15\] = \(recon\.norm|recon = \(last_h @ up_f\.v\) @ up_f\.u|thresh = abs_p\.mean")
    check("frontier_cell activations use [z, 0...0]; feature 15 is |h V U| / |h|; duty threshold is the mean", len(pad) == 5, show(pad, "olr08b/bpd_frontier.py"))

    print("\n== 8. D-6  Train/inference decomposer mismatch and a single Haar draw")
    mm = grep(models, r"BPDFrontierDecomposer\.from_model\(m, rank_c=bpd_rank, learned=False, seed=seed\)|m, rank_c=bpd_rank, learned=bpd_learned")
    check("training uses the SVD proxy (refreshed every 80 steps); the returned decomposer is learned BPD", len(mm) == 3, show(mm, "olr08b/models.py"))
    reload_ = grep(bench, r"learned=False, seed=seed\) if arm in|bpd_learned=\(arm == \"recurrent_bpd\"\)")
    check("a resumed run rebuilds the decomposer with learned=False; a fresh run uses learned BPD", len(reload_) == 2, show(reload_, "olr08b/spent_bpd_mms_bench.py"))
    haar = grep(alloc, r"make_haar_null\(seed=101\)") + grep(bench, r"collect_probe = \(seed == SEEDS\[0\] and arm == \"recurrent_bpd\"\)")
    check("the null is one rotation (seed 101) from one model (seed 17)", len(haar) == 2, show(haar[:1], "olr08b/allocator.py") + "\n" + show(haar[1:], "olr08b/spent_bpd_mms_bench.py"))

    print("\n== 9. D-1  The BPD objective has the form assumed by Theorem D.1")
    obj = grep(bpd, r"w_hat = \(v @ u\)\.transpose|acts = x @ v|y_h = acts @ u|pass_means\.append\(acts\.abs\(\)\.mean|loss_min = stacked\.amax|loss_sw = \(stacked\[1:\]|loss = loss_faith \+ loss_beh")
    check("reconstruction depends on (v @ u) only; penalties depend on |x @ v| only", len(obj) >= 7, show(obj, "olr08b/bpd_frontier.py"))

    print("\n== 10. F  Cache lifetime, keys, ledger")
    life = grep(alloc, r"cache = ProofMemoryCache\(budget_mib=mms_budget_mib\)|env_key = f\"\{row\['file'\]\}:\{row\['line'\]\}:\{row\['col'\]\}\"")
    check("one cache per search episode; env_key is the root position only", len(life) == 2, show(life, "olr08b/allocator.py"))
    led = grep(mms, r"self\._entries\.append\(MappingProxyType\(record\)\)|return \[dict\(e\) for e in self\._entries\]")
    check("ledger entries are shallow read-only proxies; snapshot() returns shallow copies", len(led) == 2, show(led, "olr08b/mms_cache.py"))
    lru = grep(mms, r"victim_id = min\(self\._meta, key=lambda k: \(self\._meta\[k\]\.priority, self\._meta\[k\]\.seq\)\)|tbl\.move_to_end\(key\)")
    check("eviction orders by (priority, insertion seq); a read does not refresh seq", len(lru) == 2, show(lru, "olr08b/mms_cache.py"))
    rec = grep(alloc, r"\"server_ms\": r\.get\(\"request_ms\"\)|rec\[\"rw_n\"\] = len")
    check("receipts hash wall-clock server_ms and premise COUNTS, not premise lists or graph payloads", len(rec) == 2, show(rec, "olr08b/allocator.py"))
    lg = grep(session, r"if let some ci := env\.find\? n\.toName then|let \(t, gb\) ← \(addExpr ci\.type 64\)\.run")
    check("lemma_graph depends only on (environment, name)", len(lg) == 2, show(lg, "olr08/lean/Session.lean"))

    print("\n== 11. A  Harness facts used by section A")
    a1 = grep(src["olr08/search08.py"], r"\[-max_locals:\]|if n >= k_rw: break|\[:k_apply\]")
    check("menus truncate hypotheses to the last 6 and premises to the first 24 / 6", len(a1) == 3, show(a1, "olr08/search08.py"))
    a2 = grep(src["olr08/run08.py"], r"p=\{'rw':\[\],'apply':\[\]\}")
    check("a premise-enumerator timeout becomes an empty premise list (repair 0002)", len(a2) == 1, show(a2, "olr08/run08.py"))
    a3 = grep(alloc, r"if ok and ngoals and d \+ 1 < self\.max_depth:")
    check("children are expanded whenever depth allows, with no test on the number of open goals", len(a3) == 1, show(a3, "olr08b/allocator.py"))
    a4 = grep(session, r"\| g :: rest =>|let goals ← \(gs \+\+ rest\)\.filterM")
    check("every step runs on the head goal only", len(a4) == 2, show(a4, "olr08/lean/Session.lean"))

    print(f"\n{'ALL CHECKS PASSED' if FAILS == 0 else str(FAILS) + ' CHECK(S) FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
