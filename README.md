# Evidence for vllm-project/router PR 842

Scripts, rules and raw results for the comparison of main (330558d) with the PR (5f2e218).

- `RULES.md`: criteria and changes, in the order they were written. Earlier sections cover the experiments for issue 841.
- `results/c4w70*`, `results/c4w90*`: first-turn questions, 4 real vLLM workers, 70% and 90% load.
- `results/r4w*-unique*`: runs without coincidental matches. They define "had to queue" (5x their median TTFT).
- `results/chat2*`: 3-turn chats, 2 real vLLM workers.
- `results/multiturn-final.txt`: 3-turn chats, 4 emulated workers. Its "REPEATED OPENERS" part is discarded and replaced by
  `results/multiturn-repeated.txt` (see `RULES.md`).
- `*-invalid-*`: discarded runs.

The JSON files hold one row per request with timestamps, the worker and prompt length or ID, plus worker metrics every 0.5 s.
`python scripts/realcmp.py report c4w70 r4w70` prints the tables (needs aiohttp). `data/pool.json` holds the prompts as token IDs: first
questions and reply lengths from OpenAssistant/oasst1 (Apache-2.0), and a system prompt cut from this router's documentation. It was
made by `scripts/prep.py`. `scripts/multiturn.py` is set to the repeated-openers runs; `multiturn-final.txt` came from an earlier
setting of its last loop.
The paths of the router binaries, the vLLM environment and the router checkout in the scripts are specific to my machine.
