# Lean topology reader

[Results and limitations](RESULTS.md) · [Primary plan](PLAN.md) · [Compiler proof](Reader.lean)

Use this reader for equality questions about one set under nested closures, interiors and complements. It requires each side to be segmented. The included Python code checks the signed interpretation and emits Lean. Lean checking is a separate step.

## Replay without the 27B model

Run from the extracted archive root with Python 3.12, CPU PyTorch, pytest and the Python MCP SDK. Versions are in translate/environment.json. The repository uses research/lean_cgrt_hrm400 and the checkout root on PYTHONPATH. The archive supplies those Python packages together. Keep the data folder separate from the source folder. The explicit.jsonl under the package is the manifest, and the file of that name under translate contains planner responses.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = "2"
python -B -m pytest -q lcgrt_v3/lean_translate
python -B -m lcgrt_v3.lean_translate.replay translate
python -B -m lcgrt_v3.lean_translate.explicit translate
python -B -m lcgrt_v3.lean_translate.cost translate
python -B -m lcgrt_v3.lean_translate.verify translate
```

Replay recomputes the selectors and regenerates all four Lean application files and the associated readouts, failing if existing bytes differ. Verify runs the local stdio service and checks the recorded prompts, decisions and confirmation results. The six CPU state dictionaries are checked against training.json. To fit fresh models use `python -B -m lcgrt_v3.lean_translate.fit new-weights`. Each recurrent reader uses six shared residual updates and width 32. The 37,322-parameter action classifier uses 336 English examples. The 37,058-parameter direction classifier uses 32 examples. Each has a one-state control, a two-state TRM-style variant and a linear control. The latter has fewer parameters. Exact level-presence constraints pass through the research gym's certified domain projection. Learned scores only rank choices.

## Review a question

Run `python -B -m lcgrt_v3.lean_translate.service translate` as an MCP stdio command with the archive root as its working directory. Example input for the isolate tool follows.

```json
{"route":"all","question":[3,["time","regular open transform at level 2","complement"],["math","finest interior"]]}
```

Use `time` for steps performed left to right or `math` for outermost first. Natural-language headings are also accepted and can be misread. Specify each level as finest, coarsest or level followed by a number. Omit the level only for complement and identity. Up to 12 phrases per side and 95 ASCII letters, digits or spaces per phrase are allowed. Unsupported prose can still be classified incorrectly.

* Call isolate and send each returned pair of messages separately to the planner. Keep the two single-letter answers in the same order for each key. Reuse identical prompt pairs within a fixed model and protocol.
* Call reconcile with the same question and route, the responses map, and a confirmed signed request. Use an empty list for confirmed to preview the proposed reading. The independently checked request for the example is `[3,[0,-2,2],[-1]]`. Disputed choices or mismatched confirmations return no proof. Confirmation is meaningful only when supplied independently. The server cannot guarantee that independence.
* Choose `all` for every operator, or `single`, `double`, `nearest` or `linear` to skip phrases when the chosen reader agrees with a literal alias. The default is double to preserve the development protocol. The earlier shortlist and check_reading tools reproduce the two-choice experiment with natural-language headings.
* For a reviewed statement use `python -B -m lcgrt_v3.lean_profile.api '[3,[0,-2,2],[-1]]' --proof Example.lean`. Check the resulting standalone file inside the Mathlib environment.

## Check Lean

Use Lean 4.33.1 and Mathlib commit `0df444a360eaa60ab8c11dca51a86af692955474`. Run these commands in Bash from the Mathlib project with ROOT set to the archive's absolute path.

```bash
set -e
P="$ROOT/lcgrt_v3/lean_profile"
R="$ROOT/lcgrt_v3/lean_translate"
lake env lean -s 65536 -j 3 -R "$P" -o "$P/LeanProfile.olean" "$P/LeanProfile.lean"
LEAN_PATH="$P" lake env lean -s 65536 -j 3 -R "$R" -o "$R/Reader.olean" "$R/Reader.lean"
for name in Readings Diagnostic Explicit Costs
do
  LEAN_PATH="$P:$R" lake env lean -s 65536 -j 3 "$ROOT/translate/$name.lean"
done
```

The compiler prints its class vocabulary and an axiom report. The archive has the recorded kernel output in the corresponding txt files. The FSI-01 readout and paired outcomes are under translate. Regenerating fsi.json requires the repository's research_gym.scripts.evalmath_fsi_gate and EvalMath on PYTHONPATH. Its inputs are translate/paired.jsonl and the package registration.json.

## Optional local inference

Use a new directory. Training and the planner runs avoid overwriting transcripts. Supply the installed local llama-server executable and compatible Ternary Bonsai 2.5 27B GGUF. No server, GGUF or compiled Mathlib distribution is included. The local launcher binds to loopback for the duration of each run. The original 27B calls used temperature zero and seed 17. Reruns may differ across hardware and versions.

```powershell
python -B -m lcgrt_v3.lean_translate.fit fresh
python -B -m lcgrt_v3.lean_translate.trial fresh $server $model
python -B -m lcgrt_v3.lean_translate.diagnostic fresh $server $model
python -B -m lcgrt_v3.lean_translate.explicit fresh $server $model
python -B -m lcgrt_v3.lean_translate.cost fresh $server $model
```

Then repeat the replay, explicit, cost and verify commands above with fresh in place of translate. The primary plan predates the first comparison. Diagnostic, explicit and cost are separate exploratory follow-ups.
