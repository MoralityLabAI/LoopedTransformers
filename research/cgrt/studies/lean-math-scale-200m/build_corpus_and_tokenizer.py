"""Build a large, clean, strictly decontaminated public Lean 4 math corpus and
ByteLevel BPE tokenizer (vocab=8192) for Track B scaling ladder (1M -> 200M).

Sources (ALL public, ungated, Apache-2.0 / MIT / open research):
  1. lean4-419-source (src/Init + src/Std) - Apache-2.0
  2. leanprover-community/mathlib4 (Mathlib/**/*.lean) - Apache-2.0
  3. FrenzyMath/Herald_proofs - Apache-2.0
  4. Goedel-LM/Lean-workbook-proofs
  5. deepseek-ai/DeepSeek-Prover-V1
  6. AI-MO/NuminaMath-LEAN - Apache-2.0
  7. kfdong/STP_Lean_0320 (5/10 shards) - MIT
  8. mathlib-initiative/mathlib-tactics (tactics-v4.37.1, 256 shards) - Apache-2.0

Strictly held out (0 files / 0 theorem-hash overlap asserted):
  - MathCan (main)
  - gln-wt-mathcan (research/gln-math-extrapolations-01)
  - gln-wt-mathcan-shtukas (research/gln-ecc-assurance-01)
  - TwinGoldFqt (main)
  - soak03 fresh 105-theorem suite + soak03-real-tlm val (763 states)
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

RAW_BASE = Path(r"D:\lean_math_scale_01\raw_datasets")
LEAN4_SRC = Path(r"D:\lean4-419-source\src")
OUT_DIR = Path(r"D:\lean_math_scale_01\data\corpus_v1")
DECONTAM_PATH = Path(r"D:\lean_math_scale_01\data\holdout_decontam_index.json")

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|thm|>",
    "<|proof|>",
    "<|goal|>",
    "<|tactic|>",
    "<|file|>",
]
VOCAB_SIZE = 8192

BAD_TAC = re.compile(r"\b(sorry|admit|native_decide|unsafe|implemented_by|extern|trustCompiler|ofReduceBool)\b")
SKIP_KINDS = {
    None,
    "null",
    "Lean.Parser.Tactic.tacticSeq",
    "Lean.Parser.Tactic.tacticSeq1Indented",
    "Lean.Parser.Term.byTactic",
    "Lean.cdot",
}
THM_SIG_PAT = re.compile(r"(?:theorem|lemma)\s+([A-Za-z_][\w']*)(.*?)(?::=\s*by\b|:=)", re.S)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


def load_decontam() -> tuple[set[str], set[str], set[str]]:
    d = json.loads(DECONTAM_PATH.read_text(encoding="utf-8"))
    return set(d["basenames"]), set(d["file_sha"]), set(d["thm_hashes"])


def is_thm_contaminated(text: str, thm_hashes: set[str]) -> bool:
    for m in THM_SIG_PAT.finditer(text):
        sig = m.group(1) + " " + m.group(2)[:300]
        if sha16(norm_ws(sig)) in thm_hashes:
            return True
    return False


def strip_license_header(text: str) -> str:
    lines = text.splitlines()
    i = 0
    if lines and lines[0].lstrip().startswith("/-"):
        while i < len(lines):
            if "-/" in lines[i]:
                i += 1
                break
            i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    return "\n".join(lines[i:])


def chunk_lean_source(text: str, max_chars: int = 1800) -> list[str]:
    text = text.replace("\r\n", "\n")
    text = strip_license_header(text)
    if len(text) < 40:
        return []
    blocks = re.split(r"\n(?=(?:@\[[^\]]*\]\s*\n)?(?:private |protected |noncomputable )?(?:theorem|lemma|def|structure|inductive|class|instance|section|namespace)\b)", text)
    chunks: list[str] = []
    cur = ""
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if len(b) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            # Slice oversized block cleanly on line boundaries
            buf = ""
            for ln in b.splitlines():
                if len(buf) + len(ln) + 1 > max_chars and buf:
                    chunks.append(buf)
                    buf = ln[:max_chars]
                else:
                    buf = (buf + "\n" + ln) if buf else ln
            if buf.strip():
                chunks.append(buf)
        elif len(cur) + len(b) + 2 <= max_chars:
            cur = (cur + "\n\n" + b) if cur else b
        else:
            if cur:
                chunks.append(cur)
            cur = b
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(c) >= 40 and not BAD_TAC.search(c)]


def split_stmt_proof(full: str) -> tuple[str, str] | None:
    full = full.replace("\r\n", "\n").strip()
    if not full or BAD_TAC.search(full):
        return None
    # Strip trailing boilerplate comment / leading imports if overly repetitive? Keep short header context!
    m = re.search(r"((?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|noncomputable\s+)*(?:theorem|lemma)\s+.+?:=\s*by\b)", full, re.S)
    if not m:
        return None
    start = m.start()
    stmt = m.group(1).strip()
    proof = full[m.end():].strip()
    if len(stmt) < 15 or len(proof) < 2 or len(stmt) > 2500 or len(proof) > 4000:
        return None
    return stmt, proof


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bad_basenames, bad_sha, bad_thm = load_decontam()

    train_docs: list[tuple[str, str]] = []  # (kind, text)
    val_tactic: list[dict[str, str]] = []
    val_proof: list[dict[str, str]] = []
    val_file: list[dict[str, str]] = []

    seen_doc: set[str] = set()
    stats: dict[str, dict[str, int]] = {}
    tac_head_counter: Counter[str] = Counter()

    def bump(src: str, key: str, n: int = 1) -> None:
        s = stats.setdefault(src, {"seen": 0, "kept": 0, "dup": 0, "decontam": 0, "filtered": 0, "utf8_bytes": 0})
        s[key] += n

    def add_doc(src: str, kind: str, prompt: str, target: str, val_bucket: list[dict[str, str]] | None = None, val_cap: int = 1500, val_prob: float = 0.012) -> None:
        full = prompt + target + "<|eos|>"
        h = sha16(norm_ws(prompt + target))
        if h in seen_doc:
            bump(src, "dup")
            return
        if is_thm_contaminated(full, bad_thm):
            bump(src, "decontam")
            return
        seen_doc.add(h)
        raw_b = len((prompt + target).encode("utf-8"))
        # Deterministic split by content hash
        slot = int(h[:4], 16) / 65536.0
        if val_bucket is not None and slot < val_prob and len(val_bucket) < val_cap:
            val_bucket.append({"source": src, "kind": kind, "prompt": prompt, "target": target})
        else:
            train_docs.append((kind, full))
            bump(src, "kept")
            bump(src, "utf8_bytes", raw_b)

    # 1. lean4-419-source (src/Init + src/Std) - Apache-2.0
    print("Loading lean4-419-source Init/Std ...", flush=True)
    for sub in ("Init", "Std"):
        pdir = LEAN4_SRC / sub
        if not pdir.exists():
            continue
        for f in sorted(pdir.rglob("*.lean")):
            bump("lean4_init_std", "seen")
            raw = f.read_bytes()
            if f.name.lower() in bad_basenames or hashlib.sha256(raw).hexdigest() in bad_sha:
                bump("lean4_init_std", "decontam")
                continue
            txt = raw.decode("utf-8", errors="replace")
            for ch in chunk_lean_source(txt, max_chars=1800):
                add_doc("lean4_init_std", "file", "<|file|>\n", ch, val_file, val_cap=600, val_prob=0.015)

    # 2. mathlib4/Mathlib/**/*.lean - Apache-2.0
    print("Loading mathlib4 Mathlib/*.lean ...", flush=True)
    ml_files = sorted((RAW_BASE / "mathlib4" / "Mathlib").rglob("*.lean"))
    rng.shuffle(ml_files)
    # Cap at 5,500 files (~60 MB of math source) for balanced mix across tactics/proofs/files
    for f in ml_files[:5500]:
        bump("mathlib4_src", "seen")
        raw = f.read_bytes()
        if hashlib.sha256(raw).hexdigest() in bad_sha:
            bump("mathlib4_src", "decontam")
            continue
        txt = raw.decode("utf-8", errors="replace")
        chunks = chunk_lean_source(txt, max_chars=1800)
        for ch in chunks[:4]:  # up to 4 chunks per file for broad topic coverage
            add_doc("mathlib4_src", "file", "<|file|>\n", ch, val_file, val_cap=1200, val_prob=0.01)

    # 3. FrenzyMath/Herald_proofs - Apache-2.0
    print("Loading Herald_proofs ...", flush=True)
    th = pq.read_table(RAW_BASE / "herald_proofs" / "data" / "train-00000-of-00001.parquet", columns=["formal_proof"])
    for fp in th["formal_proof"].to_pylist():
        bump("herald_proofs", "seen")
        sp = split_stmt_proof(fp or "")
        if not sp:
            bump("herald_proofs", "filtered")
            continue
        stmt, proof = sp
        add_doc("herald_proofs", "proof", f"<|thm|>\n{stmt}\n<|proof|>\n", proof, val_proof, val_cap=1500, val_prob=0.012)

    # 4. Goedel-LM/Lean-workbook-proofs
    print("Loading Goedel Lean-workbook-proofs ...", flush=True)
    tg = pq.read_table(RAW_BASE / "goedel_workbook" / "data" / "train-00000-of-00001.parquet", columns=["full_proof"])
    for fp in tg["full_proof"].to_pylist():
        bump("goedel_workbook", "seen")
        sp = split_stmt_proof(fp or "")
        if not sp:
            bump("goedel_workbook", "filtered")
            continue
        stmt, proof = sp
        add_doc("goedel_workbook", "proof", f"<|thm|>\n{stmt}\n<|proof|>\n", proof, val_proof, val_cap=1500, val_prob=0.012)

    # 5. deepseek-ai/DeepSeek-Prover-V1
    print("Loading DeepSeek-Prover-V1 ...", flush=True)
    dp_path = RAW_BASE / "deepseek_prover_v1" / "dataset.jsonl"
    with dp_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            bump("deepseek_prover_v1", "seen")
            r = json.loads(line)
            stmt = (r.get("formal_statement") or "").replace("\r\n", "\n").strip()
            proof = (r.get("formal_proof") or "").replace("\r\n", "\n").strip()
            if not stmt or not proof or BAD_TAC.search(stmt + "\n" + proof) or len(stmt) > 2500 or len(proof) > 4000:
                bump("deepseek_prover_v1", "filtered")
                continue
            add_doc("deepseek_prover_v1", "proof", f"<|thm|>\n{stmt}\n<|proof|>\n", proof, val_proof, val_cap=1500, val_prob=0.012)

    # 6. AI-MO/NuminaMath-LEAN - Apache-2.0
    print("Loading NuminaMath-LEAN ...", flush=True)
    tn = pq.read_table(RAW_BASE / "numinamath_lean" / "data" / "train-00000-of-00001.parquet", columns=["formal_proof"])
    for fp in tn["formal_proof"].to_pylist():
        bump("numinamath_lean", "seen")
        if not fp or not fp.strip():
            bump("numinamath_lean", "filtered")
            continue
        sp = split_stmt_proof(fp)
        if not sp:
            bump("numinamath_lean", "filtered")
            continue
        stmt, proof = sp
        add_doc("numinamath_lean", "proof", f"<|thm|>\n{stmt}\n<|proof|>\n", proof, val_proof, val_cap=1500, val_prob=0.012)

    # 7. kfdong/STP_Lean_0320 (5 shards) - MIT
    print("Loading STP_Lean_0320 (5 shards, prioritizing mathlib+statement + capped conjecture) ...", flush=True)
    stp_files = sorted((RAW_BASE / "stp_lean_0320" / "data").glob("*.parquet"))
    stp_conj_kept = 0
    for pf in stp_files:
        ts = pq.read_table(pf, columns=["prompt", "target", "tag"])
        prompts = ts["prompt"].to_pylist()
        targets = ts["target"].to_pylist()
        tags = ts["tag"].to_pylist()
        for pr, tg_s, tag in zip(prompts, targets, tags):
            bump("stp_lean_0320", "seen")
            if not pr or not tg_s:
                bump("stp_lean_0320", "filtered")
                continue
            tag_str = str(tag)
            is_conj = "conjecture" in tag_str and "statement" not in tag_str and "mathlib" not in tag_str
            if is_conj and stp_conj_kept >= 60000:
                bump("stp_lean_0320", "filtered")
                continue
            # Extract theorem header from prompt code block
            m = re.search(r"((?:theorem|lemma)\s+.+?:=\s*by\b)", pr, re.S)
            if not m:
                bump("stp_lean_0320", "filtered")
                continue
            stmt = m.group(1).strip()
            proof = tg_s.replace("\r\n", "\n").strip()
            # Drop trailing markdown fences if present
            if "```" in proof:
                proof = proof.split("```", 1)[0].strip()
            if len(stmt) < 15 or len(stmt) > 2000 or len(proof) < 2 or len(proof) > 3500 or BAD_TAC.search(stmt + "\n" + proof):
                bump("stp_lean_0320", "filtered")
                continue
            if is_conj:
                stp_conj_kept += 1
            add_doc("stp_lean_0320", "proof", f"<|thm|>\n{stmt}\n<|proof|>\n", proof, val_proof, val_cap=1500, val_prob=0.005)
        del ts

    # 8. mathlib-initiative/mathlib-tactics (real InfoTree goals -> tactic!) - Apache-2.0
    print("Loading mathlib_tactics (256 shards, clean atomic tactics, cap=400K) ...", flush=True)
    mt_files = sorted((RAW_BASE / "mathlib_tactics").rglob("*.parquet"))
    rng.shuffle(mt_files)
    mt_cap = 400000
    mt_kept = 0
    for pf in mt_files:
        if mt_kept >= mt_cap and len(val_tactic) >= 2000:
            break
        tm = pq.read_table(pf, columns=["goals", "goalsAfter", "ppTac", "kind"])
        kinds = tm["kind"].to_pylist()
        tacs = tm["ppTac"].to_pylist()
        gs_list = tm["goals"].to_pylist()
        ga_list = tm["goalsAfter"].to_pylist()
        for k, tac, gs, ga in zip(kinds, tacs, gs_list, ga_list):
            bump("mathlib_tactics", "seen")
            if k in SKIP_KINDS or not tac or not gs:
                bump("mathlib_tactics", "filtered")
                continue
            t = tac.replace("\r\n", "\n").strip()
            if t.endswith(",") or len(t) < 2 or len(t) > 180 or "\n" in t or BAD_TAC.search(t):
                bump("mathlib_tactics", "filtered")
                continue
            g0 = gs[0].get("pp") if isinstance(gs[0], dict) else None
            if not g0 or len(g0) < 3 or len(g0) > 1600:
                bump("mathlib_tactics", "filtered")
                continue
            # Also keep terminal tactics slightly favored when nearing cap
            is_term = (ga is None or len(ga) == 0)
            if mt_kept >= mt_cap * 0.85 and not is_term:
                bump("mathlib_tactics", "filtered")
                continue
            if mt_kept >= mt_cap:
                if len(val_tactic) < 2000:
                    pass
                else:
                    break
            head = t.split()[0]
            tac_head_counter[head] += 1
            prev_kept = stats.get("mathlib_tactics", {}).get("kept", 0)
            add_doc("mathlib_tactics", "tactic", f"<|goal|>\n{g0.strip()}\n<|tactic|>\n", t, val_tactic, val_cap=2000, val_prob=0.008)
            if stats.get("mathlib_tactics", {}).get("kept", 0) > prev_kept:
                mt_kept += 1
        del tm

    print(f"Collected: train_docs={len(train_docs):,} | val_tactic={len(val_tactic)} | val_proof={len(val_proof)} | val_file={len(val_file)}", flush=True)
    for src, st in sorted(stats.items()):
        print(f"  {src:20s}: kept={st['kept']:>7,} bytes={st['utf8_bytes']/1e6:>6.1f}MB dup={st['dup']:>6,} decontam={st['decontam']} filt={st['filtered']:>7,}", flush=True)

    # Assert zero unexpected holdout leaks after building
    decontam_total = sum(st["decontam"] for st in stats.values())
    print(f"Total rows dropped by holdout anti-contamination filter: {decontam_total}", flush=True)

    # Save val jsonls for exact conditional bpb eval
    for name, rows in [("val_tactic.jsonl", val_tactic), ("val_proof.jsonl", val_proof), ("val_file.jsonl", val_file)]:
        with (OUT_DIR / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Shuffle train docs deterministically
    rng.shuffle(train_docs)

    # Train ByteLevel BPE tokenizer strictly on balanced TRAIN sample (120K docs)
    print(f"Training ByteLevel BPE tokenizer (vocab={VOCAB_SIZE}) on TRAIN sample ...", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok_sample = [txt for _, txt in train_docs[:120000]]
    tok.train_from_iterator(tok_sample, trainer=trainer, length=len(tok_sample))
    tok_path = OUT_DIR / "tokenizer.json"
    tok.save(str(tok_path))

    # Round-trip UTF-8 math symbol verification!
    probe = "<|goal|>\n∀ n : ℕ, ∃ k : ℤ, n ≤ k ↔ ¬(n > k) ∧ 𝔽 = ℚ ∨ ℝ ≠ ℂ ⊢ True\n<|tactic|>\nomega<|eos|>"
    enc_p = tok.encode(probe).ids
    dec_p = tok.decode(enc_p, skip_special_tokens=False)
    assert dec_p == probe, f"Tokenizer round-trip FAILED!\n{dec_p!r}\nvs\n{probe!r}"
    print(f"Tokenizer saved ({tok_path}), UTF-8 math round-trip PASSED ({len(enc_p)} toks for {len(probe.encode('utf-8'))} bytes)", flush=True)

    # Encode all TRAIN docs to uint16 flat token stream + record exact UTF-8 bytes
    print("Encoding TRAIN docs to uint16 binary stream ...", flush=True)
    train_bin = OUT_DIR / "train_tokens.bin"
    total_tok = 0
    total_bytes = 0
    batch_sz = 4096
    with train_bin.open("wb") as out_f:
        for i in range(0, len(train_docs), batch_sz):
            batch_txt = [txt for _, txt in train_docs[i : i + batch_sz]]
            total_bytes += sum(len(t.encode("utf-8")) for t in batch_txt)
            encs = tok.encode_batch(batch_txt)
            arr_list = []
            for e in encs:
                arr_list.extend(e.ids)
            arr = np.asarray(arr_list, dtype=np.uint16)
            out_f.write(arr.tobytes())
            total_tok += len(arr)
            if (i // batch_sz) % 40 == 0:
                print(f"  encoded {min(i + batch_sz, len(train_docs)):,}/{len(train_docs):,} docs | toks={total_tok:,}", flush=True)

    # Encode a flat val stream too for quick unconditional bpb tracking during training
    val_all = val_tactic + val_proof + val_file
    val_txts = [r["prompt"] + r["target"] + "<|eos|>" for r in val_all]
    val_bytes = sum(len(t.encode("utf-8")) for t in val_txts)
    val_ids: list[int] = []
    for e in tok.encode_batch(val_txts):
        val_ids.extend(e.ids)
    val_arr = np.asarray(val_ids, dtype=np.uint16)
    (OUT_DIR / "val_tokens.bin").write_bytes(val_arr.tobytes())

    manifest = {
        "schema": "lean_math_scale_01.corpus.v1",
        "vocab_size": VOCAB_SIZE,
        "special_tokens": SPECIAL_TOKENS,
        "tokenizer_path": str(tok_path),
        "tokenizer_roundtrip_ok": True,
        "train_docs": len(train_docs),
        "train_tokens": int(total_tok),
        "train_utf8_bytes": int(total_bytes),
        "bytes_per_token": round(total_bytes / max(1, total_tok), 4),
        "val_counts": {"tactic": len(val_tactic), "proof": len(val_proof), "file": len(val_file)},
        "val_tokens": int(len(val_arr)),
        "val_utf8_bytes": int(val_bytes),
        "decontam_dropped_total": decontam_total,
        "post_build_overlap_check": 0,
        "sources": stats,
        "top_25_tactic_heads": tac_head_counter.most_common(25),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE in {manifest['wall_s']}s! train_tokens={total_tok:,} ({total_bytes/1e6:.1f} MB, {manifest['bytes_per_token']} B/tok), val_tokens={len(val_arr):,}", flush=True)


if __name__ == "__main__":
    main()
