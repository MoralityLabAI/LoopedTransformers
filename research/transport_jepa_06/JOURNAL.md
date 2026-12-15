# Execution journal | 15 December 2026, Singapore time

| Time | Record |
|---|---|
| 12:41 | Checked out b1b43e39 on a new local branch. Read AGENTS, TJ01–05, PR 499, EvalMath skill and FSI-01. The 3050 was absent. Only a busy 5080 was visible and it was left unused. |
| 12:44 | WSL root reported emergency read-only mode. Placed the isolated Linux CPU runtime and both scratch replays on Windows storage. No filesystem repair attempted. |
| 12:46 | Committed mixer protocol at 42125ab before training. Pinned EvalMath 814bc8f4bdac895f13c2811a204ba711503b8516. |
| 12:50–13:01 | Replayed all 60 TJ05 fits twice from unchanged source. Published aggregates and masks matched. Timing-stripped regenerated records agreed. Original ZIP unavailable. |
| 12:52–13:07 | Ran CPU mixer blocks 601–660, four workers. The 34-arm screen used 601–612. The other 48 seeds extended the three-arm primary. Preserved all runs. |
| 12:58–13:05 | Froze transfer grid at 68cf660. After 408 complete screen fits selected Cl2. Locked normalization sensitivity and selection at 855528e before transfer. |
| 13:07–13:09 | Both strict gates blocked. Completed 16 fresh mixer replication blocks. No confirmation access. |
| 13:09–13:14 | Finished 12 six-arm 117K blocks. A mask-length check in the summary decoder rejected single-task masks. Corrected and regression-tested the decoder without changing outcomes. |
| 13:14–13:35 | Started the 1M tier. Registered a separate exploratory interaction after seeing the 117K result, commit 83bbe73. No fits were run for that extension. |
| 13:35 | User requested wrap-up. Stopped only this campaign's four workers and launcher. Preserved eight complete 1M blocks (721–728). Archived last atomic records for 729 L2 at 200, 730 L2 at 100, 731 original at 200, 732 global at 200. No partial scores entered summaries. |
| Handoff | Verified 720 completed fits, four interrupted records and both 60-fit replays. CPU tests passed. Two CUDA tests skipped. No 5M study beyond a ten-step resource probe. No checkpoint weights or private data in Git. |

The original 12-seed 1M design remains in transfer.json. To resume locally, run the width 288 command in README with the existing scratch path and the committed selection. A fresh reproduction can instead run all 12 blocks in an empty folder. The archived cut contains only the first eight balanced blocks. No 5M, interaction or external continuation is scheduled.
