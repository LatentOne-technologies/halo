# Play 1 results: 4-view voting for Version C on dev (STOPPED under the gate)

Run: play1-20261212T122729Z-c1, Modal app ap-qvY4D3Ktv1T74WHtla5LHS (12 H200 containers: 3 views x 4 shards).
Model: frozen Version C step800 (sha 928eedcc...), eval_arc_batched.py, batch 12 / padded budget 24576 planned over each full view file, greedy, 1 guess per input.
v0_id = overnight identity predictions (byte-identical to eval_arc_batched.py per the Phase 1 parity check). The three views are invertible: rot90 clockwise, horizontal flip, fixed colour derangement on 1..9 (0 fixed). Round-trip test: 7,378 checks over 3,624 grids, all passed (play1_multiview/test_views.py).

| method (dev, 100 tasks) | tasks | inputs (of 107) | vs C 19 |
|---|---|---|---|
| v0_id (identity, baseline) | 19 | 20 | - |
| v1_rot90 | 15 | 17 | +3 / -7 |
| v2_fliph | 12 | 13 | +2 / -9 |
| v3_color | 16 | 17 | +3 / -6 |
| 4-view plurality | 19 | 20 | +1 (2072aba6) / -1 (e048c9ed) |
| 4-view plurality + no-identity filter | 21 | 22 | +2 (2072aba6, 5b526a93) / -0 |
| 4-view oracle union (pass@4, upper bound) | 26 | 28 | +7 / -0 |

Extra (not the gated metric): top-2 vote (pass@2) is 22 tasks for both voting methods.
Tasks solved by n of the 4 views: 1 view = 8, 2 = 7, 3 = 4, 4 = 7.

Gate: best Play 1 method = 21/100 < 22/100, so Play 1 stopped. No Base extra views and no lockbox views were run.
Cost: 2.65 H200-hours summed over the 12 shards (longest shard 19.6 min), about $12 at ~$4.54 per H200-hour.
Files: play1_multiview/play1_dev_summary.json (scores, gained/lost lists), play1_dev_predictions.json (per-view raw texts + per-input vote breakdown), play1_raw_<run_id>.json (raw Modal results).

