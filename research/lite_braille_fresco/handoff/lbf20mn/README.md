# LBF-20M / LBF-20N local execution handoff

Exact original ZIP files recovered from the ChatGPT conversation. This is a delivery-only branch; it does not alter main, the pinned 20M experiment, or the pilot code. The 20N expanded campaign and Lean verification remain to be executed.

## Files

- lbf20m-run-and-audit.zip (164942 bytes), SHA-256 abc11e7d3e2c9dd798608feae0bb81839d43349e1c2568c0ba178325db325de6. Includes the original CI artifact, inherited 20L archive, separate fresh reference, verification scripts and RUN_PROMPT.md.
- lbf20n-boundary-gym-pilot.zip (46403 bytes), SHA-256 593911b02c2c180bf51e865be64effa486054a157e918cf24d289f87b1944101. Includes standalone pilot, frozen specification, prompt and sandbox receipts.

Both ZIP CRC checks and all included SHA256SUMS entries were verified before transfer. Git blob IDs match the original bytes exactly.

## Retrieve without changing the checkout

From PowerShell (adjust repository path if needed):

```powershell
$repo = "C:\Users\patri\LoopedTransformers"
$dst = Join-Path $env:USERPROFILE "Downloads\lbf20mn-handoff"
New-Item -ItemType Directory -Force $dst | Out-Null
git -C $repo fetch origin refs/heads/research/lbf20mn-local-handoff-20261201
if ($LASTEXITCODE -ne 0) { throw "fetch failed" }
$rev = (git -C $repo rev-parse FETCH_HEAD).Trim()
$transfer = Join-Path $dst "handoff-tree.zip"
git -C $repo archive --format=zip --output="$transfer" "${rev}:research/lite_braille_fresco/handoff/lbf20mn"
if ($LASTEXITCODE -ne 0) { throw "archive failed" }
Expand-Archive -LiteralPath $transfer -DestinationPath $dst
Get-FileHash -Algorithm SHA256 (Join-Path $dst "lbf20m-run-and-audit.zip")
Get-FileHash -Algorithm SHA256 (Join-Path $dst "lbf20n-boundary-gym-pilot.zip")
```

Require the two hashes above before extracting the original ZIPs into separate new folders. Follow RUN_PROMPT.md in the 20N bundle: finish missing external custody checks on the five existing 20M repetitions at tested source 40824b86e72da8fe54874ec9d9619d41b2706488; do not rerun them. Then execute the unchanged 20N pilot using the nested original 20M artifact via --retro-archive. Only then implement and run the expanded campaign according to LBF_20N_SPEC.md. Preserve the user's checkout and local receipts. CPU only, no paid model calls, no training. This handoff branch is not the future 20N integration branch.
