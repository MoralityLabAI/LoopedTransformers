"""Summarize frozen pilot evidence; never selects or changes a model."""
import json, math, statistics
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research_gym.scripts import specialist_value_pilot_v0_1 as p

def wilson(k,n):
    z=1.96
    den=1+z*z/n
    mid=(k/n+z*z/(2*n))/den
    half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den
    return [max(0,mid-half),min(1,mid+half)]

def main():
    p.verify()
    backend=p.read(p.OUT/"backend.json")
    training=[p.read(p.OUT/(f+"_"+str(s)+"_training.json")) for f in p.FAMILIES for s in (401,409)]
    hooks={f:{a:p.read(p.OUT/("hook_"+f+"_"+a+".json")) for a in ("alone","learned401","learned409","exact")} for f in p.FAMILIES}
    total={a:sum(sum(r["correct"] for r in hooks[f][a]["rows"]) for f in p.FAMILIES) for a in ("alone","learned401","learned409","exact")}
    raw={f:{a:sum(r["correct"] for r in backend[f][a]) for a in backend[f]} for f in p.FAMILIES}
    latency={a:sum(sum(r["seconds"] for r in backend[f][a]) for f in p.FAMILIES) for a in ("learned401","learned409","exact")}
    infra=all(h["returncode"]==0 and not h["forbidden_tool_event"] for fam in hooks.values() for h in fam.values())
    gates={
        "all_inference_batches_completed":infra,
        "both_raw_specialists_11_of_12_every_family":all(raw[f][a]>=11 for f in p.FAMILIES for a in ("learned401","learned409")),
        "both_assisted_seeds_at_least_10pp_above_llm":all((total[a]-total["alone"])/36>=.10 for a in ("learned401","learned409")),
        "no_family_loses_more_than_one_to_llm":all(sum(r["correct"] for r in hooks[f][a]["rows"])>=sum(r["correct"] for r in hooks[f]["alone"]["rows"])-1 for f in p.FAMILIES for a in ("learned401","learned409")),
        "both_assisted_seeds_match_or_exceed_exact":all(total[a]>=total["exact"] for a in ("learned401","learned409")),
        "backend_latency_comparison_has_equal_or_better_correctness":all(raw[f][a]>=raw[f]["exact"] for f in p.FAMILIES for a in ("learned401","learned409")),
        "both_backends_twice_as_fast_as_exact":all(latency[a]<=latency["exact"]/2 for a in ("learned401","learned409")),
    }
    status="INCONCLUSIVE_INFRASTRUCTURE" if not infra else "SCREEN_POSITIVE_REQUIRES_CONFIRMATION" if all(gates.values()) else "NO_GO_FOR_FROZEN_RECIPE"
    usage={}
    for fam in hooks.values():
        for hook in fam.values():
            for k,v in hook["usage"].items():
                if isinstance(v,(int,float)): usage[k]=usage.get(k,0)+v
    result=dict(status=status,gates=gates,raw_correct_out_of_12=raw,assisted_correct_out_of_36=total,
        wilson95={a:wilson(k,36) for a,k in total.items()},backend_seconds=latency,
        training_cpu_seconds=sum(t["cpu_seconds"] for t in training),
        training_wall_seconds=sum(t["wall_seconds"] for t in training),
        max_training_rss_bytes=max(t["peak_rss_bytes"] for t in training),
        parameters_per_specialist=sorted(set(t["parameters"] for t in training)),
        measured_hook_usage=usage,hook_wall_seconds=sum(h["wall_seconds"] for fam in hooks.values() for h in fam.values()),
        source_hashes=p.source_hashes(),artifacts={str(x.relative_to(p.OUT)):p.digest(x) for x in p.OUT.glob("*") if x.is_file()})
    p.save(p.OUT/"summary.json",result)
    lines=["# Specialist-value pilot v0.1 — evidence report","",
        "Decision: "+status+".","",
        "This is a 36-question constructed-diagnostic screen, not an official INTELLECT-3 or ARC-AGI-2 score. It tests the frozen recipe, not the whole research direction.",
        "","## End-to-end results","",
        "| System | Correct / 36 | Wilson 95% interval |",
        "| --- | ---: | --- |"]
    for a,k in total.items():
        lo,hi=wilson(k,36)
        lines.append(f"| {a} | {k}/36 | {lo:.1%}–{hi:.1%} |")
    lines+=["","Intervals are descriptive for this small constructed sample; they do not resolve heterogeneous-task or public-LLM exposure uncertainty.",
        "","## Learned capability before LLM correction","",
        "| Family | Learned 401 / 12 | Learned 409 / 12 | Exact / 12 |",
        "| --- | ---: | ---: | ---: |"]
    for f in p.FAMILIES:
        lines.append(f"| {f} | {raw[f]['learned401']} | {raw[f]['learned409']} | {raw[f]['exact']} |")
    lines+=["","## Every family and structural stratum","",
        "| Family | Stratum | LLM-only / 4 | Assisted 401 / 4 | Assisted 409 / 4 | Exact-assisted / 4 |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for f in p.FAMILIES:
        for s in ("in_range","longer","composition"):
            counts=[sum(r["correct"] for r in hooks[f][a]["rows"] if r["stratum"]==s) for a in ("alone","learned401","learned409","exact")]
            lines.append("| "+f+" | "+s+" | "+" | ".join(map(str,counts))+" |")
    lines+=["","## Frozen gates",""]
    lines += ["- "+k+": "+("PASS" if v else "FAIL") for k,v in gates.items()]
    lines+=["","## Resources","",
        f"- Six models, {result['parameters_per_specialist']} parameters each; 1,500 fixed steps per run, no model/seed selection.",
        f"- Training: {result['training_cpu_seconds']:.2f} CPU seconds ({result['training_cpu_seconds']/3600:.3f} hours), below the four-hour ceiling.",
        f"- Training wall time: {result['training_wall_seconds']:.2f} seconds. Maximum sampled RSS: {result['max_training_rss_bytes']/2**20:.1f} MiB.",
        f"- Twelve evaluation hook batches: {result['hook_wall_seconds']:.2f} wall seconds.",
        "- Measured evaluation token fields: "+json.dumps(usage,sort_keys=True)+".",
        "- Backend elapsed seconds across all 36 cases: "+json.dumps(latency,sort_keys=True)+".",
        "- Paid API calls and pod launches: zero. Codex hooks consume the existing ChatGPT/Codex allowance.",
        "- Token totals exclude this research conversation and two transport probes (27,294 input tokens and 16 output tokens reported across those probes). They are not total weekly consumption.",
        "- Corpus-generation/setup time and failed-launch CPU time were not metered. Do not present training-only costs as complete end-to-end cost.",
        "","## Interpretation and boundaries","",
        "The LLM is the researcher/orchestrator. The six tiny models learned new supervised behavior from scratch: direct Boolean evaluation, parity-graph query classification, and Mathador action viability for search ranking. They were not asked to train other models.",
        "",
        "Assisted arms receive one automatically invoked, fallible specialist answer. The LLM may correct it. This is forced specialist assistance, not learned tool selection; end-to-end correctness cannot by itself be attributed to the tiny model.",
        "",
        "Boolean tasks exclude arithmetic/factual leaves. Web tasks exclude the defective optional quantified branch. Mathador uses safe binary-expression grammar and exact rational checking; both backends use the same 32-state search budget, differing only in action ranking. All three are restricted constructed diagnostics.",
        "",
        "The Windows memory-monitor failure occurred before any optimizer update. Its repair and failed launch are preserved in docs/specialist_value_pilot_windows_amendment_v0_1.md; frozen data/model/optimizer settings were not changed.",
        "",
        "Source audit counterexamples remain preserved. No official held-out rows, ARC queries, or previous learned gate tables were used. Training/validation/test question hashes are globally disjoint. Validation sets were frozen but not used for model selection. Structural diagnostic families are defined in the registration.",
        "",
        "A NO-GO applies to this frozen small-model recipe and assistance interface. It is not proof that all learned specialists fail, that recurrence is useless, or that an LLM cannot design better training recipes. A positive screen would require a separately authorized larger confirmation study.",
        "",
        "The runner uses the supported [Codex non-interactive interface](https://learn.chatgpt.com/docs/non-interactive-mode), following OpenAI Docs. Authenticated hook probes returned successfully; evaluation receipts retain all emitted events. No shell-tool event is permitted by the registered evaluator.",
        "",
        "No automatic follow-up training or architecture sweep is authorized.",
        "","## Reproduction","",
        "Frozen registration: configs/specialist_value_pilot_v0_1.json. Main runner: research_gym/scripts/specialist_value_pilot_v0_1.py. Training uses specialist_value_pilot_windows_v0_1.py for corrected Windows RAM monitoring.",
        "",
        "All outputs are exclusive-create; rerunning against existing artifact paths fails instead of overwriting evidence. Per-case backend/hook receipts, model checkpoints, corpus manifest and source hashes are in experiments/specialist_value_pilot_v0_1. Each completed training/evaluation step was committed separately.",
        ""]
    with (ROOT/"reports/specialist_value_pilot_v0_1.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines))
    print(json.dumps({k:v for k,v in result.items() if k not in ("artifacts","source_hashes")},indent=2))

if __name__=="__main__": main()
