"""Keep the original frontier stratum and add one local-rich task per other module."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_router.split import read

from .data import read_lines


def selection(folder):
    primary = read(folder / "dev.json")
    busy = {p["module"] for p in primary}
    pool = read(folder / "coverage/dev.json")
    packets = read_lines(folder / "coverage/dev.mcp.jsonl")
    counts = {r["key"]: len(r["candidates"]) for r in read_lines(folder / "queries.jsonl")}
    by_key = {}
    selected = {}
    for p, packet in zip(pool, packets, strict=True):
        k = p["key"]
        if packet["key"] != k or k in by_key:
            raise ValueError("Mismatched source")
        by_key[k] = packet
        if p["module"] in busy or len(p["prefix"]) > 60000 or counts.get(k, 0) < 4:
            continue
        selected.setdefault(p["module"], []).append(p)
    extra = [min(selected[m], key=lambda p: digest("local-proof-v1/" + p["key"])) for m in sorted(selected)]
    panel = primary + extra
    evidence = [by_key[p["key"]] for p in panel]
    if evidence[: len(primary)] != read_lines(folder / "dev.mcp.jsonl"):
        raise ValueError("Changed frontier evidence")
    return panel, evidence


def prepare(folder, check=False):
    panel, packets = selection(folder)
    if check:
        if read(folder / "panel.json") != panel or read_lines(folder / "panel.mcp.jsonl") != packets:
            raise ValueError("Panel changed")
    else:
        save(folder / "panel.json", panel)
        with (folder / "panel.mcp.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for packet in packets:
                print(json.dumps(packet, ensure_ascii=False), file=stream)
    print("frontier", len(read(folder / "dev.json")), "total", len(panel), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    prepare(**vars(a.parse_args()))
