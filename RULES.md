# Rules fixed before any data was collected

Question: on unmodified main, does comparing prefixes by token (instead of by reusable KV block)
make `cache_aware` send requests to a busier worker, often enough to cause queueing?

- Router: vllm-project/router 6e43dd58, unmodified, release build, `--policy cache_aware`, all other options default.
- Workers: 2 x vLLM 0.36.0 (block size 64) serving Qwen3-0.6B on one RTX 4070 SUPER, `--max-num-seqs 16`.
- Arms, same binary, same arrival times, same prompt and output lengths:
  - `real`: shared system prompt + real user prompt (OASST1, English, first turns, no repeats within a run).
  - `unique`: the same, but the first user token is replaced by one that no other request uses. Every worker then
    matches exactly the shared prefix, so main falls through to "least loaded". This stands in for "no bug".
- The shared prefix ends at a different place inside a 64-token block for each seed: offsets 6, 19, 32, 45, 58
  for seeds 1-5. A fixed offset could be picked to make the bug look large or small.
- Prompts are sent as token IDs, so the router needs no tokenize call to the workers.
- Both workers are credited with the shared prefix through the router before measuring.
- Primary rate: 70% of the closed-loop capacity measured with 32 concurrent requests.
- 5 seeds. Arm order alternates by seed. Each run gets a new router and empty worker prefix caches.
- A run is invalid if: any request fails, warm-up did not reach both workers, any routing decision is
  `missing_tokens`, or any vLLM preemption occurs. `load_imbalance` decisions are reported, not excluded.
- Primary metric: share of requests that had to wait for a slot, measured as TTFT > 5x the P50 TTFT of the
  `unique` arm of the same seed. Also reported: TTFT P50/P99, max/mean in-flight, waiting, prefix cache hits.
- The problem counts as confirmed on real vLLM if the primary metric is higher in `real` than in `unique`
  in all 5 seed pairs. Otherwise it is reported as not confirmed or inconclusive.

Known limits: both workers share one GPU, so a busy worker also slows the idle one and TTFT differences may be
understated. `unique` also removes the few real block hits that coincidental matches complete.

## Amendment after the pilot, before any full run (criteria unchanged)

Calibration: 5.73 and 5.67 req/s, so the primary rate is 4.0 req/s (70%).
The pilot (seed 3, 300 requests per arm) was valid. At 4.0 req/s neither arm had a waiting request, although 34.7% of the
`real` requests went to a busier worker with no more cached blocks. The primary metric may therefore be 0 in both arms.
Added: a second rate of 5.1 req/s (90%), same seeds, arms and checks. It is secondary. 4.0 req/s stays primary, and
both are reported whatever they show. 600 requests per run.
## Amendment during r70 (harness bug)

r70-unique-s1 was marked invalid because the client treated the generated word "error" as an error message. No request
failed. The check now looks for a top-level `error` key. Runs hit by this are rerun under the same settings after the
sweep, and the original files are kept with `-invalid-` in the name.
## Amendment during r70 (outside interference), applied to both arms

In r70-real-s2 both workers slowed down together from second 110 to 160 and then recovered. Mean time in a running slot was
13-14 s, against 2.5-5.8 s in every other window so far. At full load (32 running, 5.7 req/s) it is 5.6 s, so routing alone
cannot explain it. Something outside the experiment slowed the GPU; the cause is unknown. That run favoured the hypothesis
(P99 TTFT 13.9 s) and is discarded.
Rule: a run is invalid if in any 10 s window with more than 6 running requests, running requests / completion rate exceeds 8 s.
Discarded runs are rerun and the original files are kept.
## Result of the real-vLLM sweep, and a follow-up fixed before running it

Primary metric higher in `real` in 4 of 5 pairs at 70%, and 4 of 5 at 90%. The rule asked for 5 of 5, so queueing caused by
this ranking is NOT confirmed on two real workers.
Follow-up: the unmodified main binary in front of 2, 4 and 8 EMULATED workers (scripts/emulate.py), 70% load, same arms,
seeds and offsets, 2,500 requests per run. Same rule: for each worker count, confirmed only if `real` queues more in 5 of 5.
Emulated workers have no KV cache and no shared GPU, so this shows routing and queueing only, not model speed.
## Result of the emulated follow-up

- 2 workers mean real/unique: queued 9.9% / 1.9%, p99 2.28 / 0.62 s, max/mean 1.18 / 1.04; real worse in 5/5
- 4 workers mean real/unique: queued 13.2% / 0.4%, p99 2.92 / 0.12 s, max/mean 1.38 / 1.07; real worse in 5/5
- 8 workers mean real/unique: queued 26.5% / 0.0%, p99 8.20 / 0.08 s, max/mean 2.18 / 1.10; real worse in 5/5

Confirmed for 2, 4 and 8 emulated workers (5 of 5 each).

## Four real vLLM workers, fixed before running

- 4 x vLLM 0.36.0 on the same GPU, `--max-num-seqs 8` each (32 slots in total, as before), KV cache 0.6 GiB each, shared
  prefix 1,024 tokens + offset. Slots and prefix are smaller only so that 4 workers fit in memory.
- Same unmodified router binary, arms, seeds, offsets and validity checks. 800 requests per run.
- Rates: 70% (primary) and 90% (secondary) of the closed-loop capacity with 32 concurrent requests.
- The slow-GPU limit is 1.45 x the full-load time per request (32 / capacity), the same ratio as the 8 s used before.
- Same rule: confirmed at a rate only if `real` queues more than `unique` in 5 of 5 seeds. Both rates are reported.
- `--max-model-len 4096`: the first start failed because 8192 does not fit a 0.6 GiB KV cache. No data had been collected.
- Capacity 5.08 and 5.04 req/s, so the rates are 3.5 (70%) and 4.6 (90%) req/s and the slow-GPU limit is 9.2 s.

## Result with four real vLLM workers

- 70%: `real` queued more in 5 of 5 seeds, mean 12.6% against 0.3%. Confirmed.
- 90%: `real` queued more in 5 of 5 seeds, mean 43.8% against 16.7%. Confirmed.
- One run (r4w70-real-s2) was discarded by the slow-GPU rule and rerun.

## Main against the fix, fixed before running

- Fix: commit 39ab018 on 1654cb9. Main binary: 330558d (non-test source outside this fix is identical).
- Emulated workers first (4, 8, 2 workers, 70% load, 5 seeds, `real` arm only, order alternates by seed), then 4 real vLLM
  workers with the settings used before.
- The fix is reported as reducing queueing at a setting only if it queues less than main in 5 of 5 seeds. Everything is reported.

## Independent review of the first fix, and a multi-turn check fixed before running

The first fix (39ab018) lost second-turn KV reuse: vLLM also caches generated tokens, the router's tree does not record them, and
a small token lead was the only sign. The comparison of 39ab018 was stopped (results/compare-emulated.txt is partial).
New rule in the fix (b14b73b): among equal block counts, prefer a worker that served the prompt this request continues.
Check (scripts/multiturn.py): main, first fix and new fix with 3-turn chats. The new fix passes only if its hit rate and its
turn 2 same-worker share are within 1 percentage point of main or better at both loads.

## Final comparison, fixed before running

Head: 5f2e218d347b8d5b8ac54b5abd021e634f90711e. Main binary: 330558d.
1. Multi-turn with emulated workers (main, fix). Same pass rule as above. Extra arm, reported only: every opener is short and used
   by two chats, the known worst case.
2. 4 real vLLM workers, first-turn questions, settings as in the r4w runs, 3.5 (primary) and 4.6 req/s, 800 requests, 5 seeds,
   order alternates. "Queued" uses the same limit per seed as before (5x the P50 TTFT of the unique run). The fix is reported as
   reducing queueing at a rate only if it queues less in 5 of 5 seeds. Hit rate must not drop by more than 0.5 points in any seed.
3. 2 real vLLM workers, 3-turn chats, 16 slots and 2.5 GiB KV cache each, prefix 1,024 + offset, 4.0 req/s, 150 chats, 5 seeds.
   Pass: mean hit rate and turn 2 same-worker share within 1 point of main or better. Queueing is reported only.
Same validity checks and slow-GPU rule (9.2 s for 4 workers, 8 s for 2). Discarded runs are rerun and kept.

## Two corrections before the 4-worker comparison

- Repeated openers: the emulated workers gave identical answers to identical prompts, so both workers held the same response and
  the arm could not show a loss. It is rerun with a different answer for every request. The first result is discarded
  (results/multiturn-final.txt keeps it).
- The 4-worker comparison never started: free GPU memory stayed at 9.3 GB, under the 9.5 GB limit, which was an early estimate. The
  measured peak for 4 workers was 8.4 GB. KV cache is now 0.55 GiB per worker (peak about 8.2 GB) and the start limit is 9.25 GB.
  The running limit (stop under 1 GB free) is unchanged. Main and the fix use the same settings. No data had been collected.
