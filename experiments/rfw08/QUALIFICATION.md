# RFW-08A CPU qualification

Status: `PREPARED_CPU_SMOKE_PASS`; full registered development grid remains unrun. Parent: RFW-07 `e6fbdfe2dca04a6ae119972b2a4b7b1985da1516`.

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, Linux 6.18.64 x86_64 glibc 2.41, single Torch thread. No GPU/NPU/model downloads or sealed data.

- `python gym.py --test-only`: PASS, 13,488 sampled exact sparse/dense transition, capacity and canonical-state checks plus targeted alias, guard, reset/release and malformed-mask tests.
- `python gym.py --smoke --out smoke`: PASS, 288 instruction receipts, 12 cases, one fit, two development roots and one stress root, 16 optimizer steps per model.
- `python report.py --run smoke --replay`: PASS, all event and case records reproduced from the retained checkpoint.
- `python evalmath_preflight.py --pilot smoke/pilot.json --strict --report --out smoke/evalmath_gate.json`: exit 2, BLOCKED, `NO_POSITIVE_PILOT_SIGNAL` (two dev roots, deliberately tiny unsealed smoke; insufficient sham calibration).

Smoke is a software qualification only. It failed the scientific/engineering targets: learned exact footprint 28.23%, base-only 70.97% (pooled dev events); learned vs strongest simple baseline root-macro -44.75 pp; learned vs strongest sham root-macro 0 pp; cap8 program overflow 37.5%; zero incorrect guarded commits. The consumer correct table entries are 392/2,048. Retain these negative diagnostics; no trained-architecture or acceleration claim.

The default protocol has 3,072 development programs (50,016 events) and 1,536 length-stress programs (54,768 events), across three fixed fits and 96 disjoint evaluation roots. Steps within each program template are correlated. These counts are planned, not measured.

Source fingerprints (SHA-256):

```
6dfbca1c6a19fae6959497064596679ddb2276e3d942765d23c2ac1e4eb2f0de  vm.py
aff0e610f6201931b2c2cc62a2a1c5fbd7b4fd4a0eb54396ecb4b02774b8de02  gym.py
05e81973c89047450fb83decceafa769da1196d4c80135e362e9ea8ab5f5e86c  report.py
397f0c3e5f53877c477a9ebdc40672819a1ab4ebb41be6b9e9dde5a21444b42d  protocol.json
9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602  evalmath_preflight.py
```

The full downloadable archive includes the source, workorder, protocol, pinned preflight, smoke checkpoint and raw receipts. Its SHA256SUMS covers each member except itself. Compact smoke gate, root-count and pilot receipts are retained on the research branch. No full dev execution or confirmation is authorized by qualification.
