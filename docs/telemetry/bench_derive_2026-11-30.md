# Runtime bookkeeping per step, 2026-11-30

Command: `PYTHONPATH=src:tests uv run python scripts/bench_derive.py --sizes 10,100,1000,10000,20000,40000`.
Apple M4 Pro, macOS, Python 3.12.12, one process, nothing else running. No model calls.

A step is one `derive` and two appends (the action's Started and Finished facts). An append
re-reads the file to count its lines for `seq`, writes one line and fsyncs. On macOS `fsync`
does not force data to the device as it does on Linux, so the append column is not portable:
on another machine the review measured 0.7 ms at 1,000 events, 6.1 ms at 10,000 and 10.9 ms at
40,000.

Tool results of 2000 bytes. Threshold 13 ms per step (one derive and two appends).

| Events | Turns | derive, median | append, median | per step | per step / threshold | restore, median |
|---|---|---|---|---|---|---|
| 9 | 2 | 0.005 ms | 0.079 ms | 0.162 ms | 0.01 | 0.263 ms |
| 97 | 24 | 0.040 ms | 0.107 ms | 0.253 ms | 0.02 | 0.521 ms |
| 997 | 249 | 0.380 ms | 0.401 ms | 1.183 ms | 0.09 | 3.382 ms |
| 9,997 | 2,499 | 3.970 ms | 2.518 ms | 9.005 ms | 0.69 | 47.335 ms |
| 19,997 | 4,999 | 8.043 ms | 5.001 ms | 18.046 ms | 1.39 | 106.328 ms |
| 39,997 | 9,999 | 16.227 ms | 10.178 ms | 36.583 ms | 2.81 | 214.108 ms |

Per step reaches the 13 ms threshold at about 14,400 events (about 3,600 turns), interpolating
between 10,000 and 20,000 events. The earlier replay-only figure (about 33,000 events) left the
appends out.
