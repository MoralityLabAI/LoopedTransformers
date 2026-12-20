"""Build cross-file premise queries from the approved development partition."""

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from lcgrt_v3.lean_apply.corpus import DECL, boundary
from lcgrt_v3.lean_apply.parents import ancestors
from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_hybrid.corpus import path
from lcgrt_v3.lean_mesh.context import rs
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import SIMPLE, assemble, read
from lcgrt_v3.lean_transfer.data import dump, heads, mentions, query, read_lines
from lcgrt_v3.lean_transfer.panel import partition


def split(root):
    source = root / "resolution-dev.json"
    if sha(source) != read(root / "transfer/split.json")["source"]:
        raise ValueError("Development source changed")
    files = read(source)
    graph, old, train, new, _ = partition(root, files)
    skip = {p.module for f in ("transfer", "apply") for p in problems(root / f / "panel.json").values()}
    disallow = skip.union(*(graph[m] for m in skip))
    fresh = new - disallow
    if not fresh or fresh & train or any(set(graph[m]) - old for m in train):
        raise ValueError("Unexpected dependency split")
    return files, graph, train, fresh, skip


def rows(files, graph, modules, training):
    index = {}
    for module in sorted(modules):
        if not graph[module]:
            continue
        code = files[path(module)]
        for m in DECL.finditer(code):
            chunk = m[0]
            i = boundary(chunk)
            if i is None or not SIMPLE.match(chunk):
                continue
            name = m[1]
            before = code[: m.start()]
            body = chunk[i + 2 :].strip()
            if not body or before.rstrip().split("\n")[-1].startswith("@["):
                continue
            header = chunk[:i] + ":= by"
            local = heads(before, name)
            taken = {name, *[x["name"] for x in local]}
            candidates = []
            for parent in reversed(graph[module]):
                if parent not in index:
                    index[parent] = heads(files[path(parent)], "")
                for c in index[parent]:
                    if c["name"] not in taken and c["kind"] in ("lemma", "theorem"):
                        taken.add(c["name"])
                        candidates.append(c)
            if len(candidates) < 4:
                continue
            key = digest(f"imports-v1/{module}/{m.start()}/{name}")[:16]
            namespace = []
            for line in before.splitlines():
                if start := rs._NS_RE.match(line):
                    namespace.append(start[1])
                elif (end := rs._END_RE.match(line)) and namespace and end[1] == namespace[-1]:
                    namespace.pop()
            full = ".".join([*namespace, name]) if not name.startswith("_root_.") else name
            task = SimpleNamespace(
                task_id=key,
                module=module,
                rel_path=path(module),
                decl_name=name,
                namespace=".".join(namespace),
                full_name=full,
                line=before.count("\n") + 1,
                imports=tuple(rs._IMP_RE.findall(code)),
                split="dev_train" if training else "dev_val",
                prefix_code=before + header,
            )
            row = {"key": key, "module": module, "name": name, "header": header, "candidates": candidates}
            yield row, task, body


def select(pool, graph, cap=16):
    """One case per module. No panel target can occur in another panel context."""
    selected = []
    used = set()
    for score, p in sorted(pool, key=lambda item: (item[0], digest("pair-issue/" + item[1].key))):
        if p.module in used or any(
            x.module in graph[p.module] or p.module in graph[x.module] for x in selected
        ):
            continue
        used.add(p.module)
        selected.append(p)
        if len(selected) == cap:
            break
    return selected


def prepare(root, folder):
    files, graph, train, new, prior = split(root)
    folder.mkdir(parents=True, exist_ok=False)
    seen = set()
    keys = set()
    eligible = 0
    with (folder / "fit.jsonl").open("x", encoding="utf8", newline="\n") as out:
        for r, t, body in rows(files, graph, train, True):
            seen.add(" ".join(r["header"].split()))
            eligible += 1
            labels = mentions(r, body)
            if labels:
                dump(out, {**r, "labels": labels})
                keys.add(r["key"])
    print("fit with parent references", len(keys), "out of", eligible, flush=True)
    options = []
    with (folder / "queries.jsonl").open("x", encoding="utf8", newline="\n") as out:
        for r, t, body in rows(files, graph, new, False):
            if r["key"] in keys or " ".join(r["header"].split()) in seen:
                continue
            keys.add(r["key"])
            dump(out, r)
            # A length stratum only. No reference names or exact expressions enter selection.
            if len(body) > 320:
                continue
            p = assemble(t, graph[r["module"]], files)
            if len(p.prefix) > 100000 or not any(
                c["kind"] in ("lemma", "theorem") for c in query(p)["candidates"]
            ):
                continue
            if ancestors(p) != r["candidates"] or p.header != r["header"]:
                raise ValueError("Inlined parent pool differs")
            # Prefer references of up to 160 characters, irrespective of their form.
            options.append((int(len(body) > 160), p))
    panel = select(options, graph)
    save(folder / "panel.json", [asdict(p) for p in panel])
    if list(problems(folder / "panel.json").values()) != panel or not panel:
        raise ValueError("No valid panel")
    save(
        folder / "split.json",
        {
            "fit": sorted(train),
            "new": sorted(new),
            "skipped_panels": sorted(prior),
            "source": sha(root / "resolution-dev.json"),
            "fit_available": eligible,
            "pool": len(options),
            "modules": len({p.module for _, p in options}),
            "parents": {p.module: graph[p.module] for p in panel},
        },
    )
    save(
        folder / "corpus.json",
        {
            k.split(".")[0]: {"sha256": sha(folder / k)}
            for k in ("fit.jsonl", "queries.jsonl", "panel.json", "split.json")
        },
    )
    print(
        "evaluation",
        len(read_lines(folder / "queries.jsonl")),
        "options",
        len(options),
        "panel",
        len(panel),
        "characters",
        sum(len(p.prefix) for p in panel),
    )


def reveal(root, folder):
    from .plan import check

    check(folder)
    files, graph, _, new, _ = split(root)
    with (folder / "labels.jsonl").open("x", encoding="utf8", newline="\n") as out:
        held = {r["key"]: r for r in read_lines(folder / "queries.jsonl")}
        for r, t, body in rows(files, graph, new, False):
            if r["key"] in held:
                if r != held.pop(r["key"]):
                    raise ValueError("Different query")
                dump(out, {"key": r["key"], "labels": mentions(r, body)})
        if held:
            raise ValueError("Unmatched query")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--reveal", action="store_true")
    args = ap.parse_args()
    (reveal if args.reveal else prepare)(args.root, args.folder)
