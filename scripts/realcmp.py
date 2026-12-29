"""realcmp.py: main against the fix with real vLLM workers (settings from the BENCH_* environment, see RULES.md).

realcmp.py first RATE N PHASE     first-turn questions, same workload as bench.py `real`
realcmp.py chats RATE SESSIONS PHASE   3-turn chats; the client repeats the generated token IDs in the next turn
realcmp.py report PHASE [BASE_PHASE]   tables; BASE_PHASE holds the `unique` runs that define "queued"
"""
import asyncio, json, random, sys, time
import aiohttp
import bench

BIN = {"main": bench.ROOT / "bin/vllm-router-330558de", "fix": bench.ROOT / "bin/vllm-router-final"}
TURNS = 3
KEYS = ("prefix_cache_hits", "prefix_cache_queries", "num_preemptions")


async def ask(s, prompt, out):
    r = dict(t_sent=time.monotonic(), worker=None, t_first=None, ids=[], err=None)
    body = dict(model=bench.MODEL, prompt=prompt, max_tokens=out, ignore_eos=True, temperature=0, stream=True, return_token_ids=True)
    async with s.post(f"http://127.0.0.1:{bench.RPORT}/v1/completions", json=body) as resp:
        r["worker"] = resp.headers.get("x-bench-worker")
        if resp.status != 200:
            r["err"] = f"{resp.status} {(await resp.text())[:200]}"
        async for line in resp.content:
            if line.startswith(b"data: {"):
                d = json.loads(line[6:])
                if "error" in d:
                    r["err"] = str(d)[:200]
                    continue
                if r["t_first"] is None:
                    r["t_first"] = time.monotonic()
                r["ids"] += (d["choices"][0].get("token_ids") or []) if d.get("choices") else []
    r["t_end"] = time.monotonic()
    if len(r["ids"]) != out:
        r["err"] = r["err"] or f"got {len(r['ids'])} of {out} token ids"
    return r


async def chats(seed, rate, sessions):
    rng = random.Random(seed)
    items = rng.sample(bench.D["pool"], sessions * TURNS)
    shared = bench.D["system"][:bench.BASE + bench.OFFSETS[seed] - len(bench.D["close"])] + bench.D["close"]
    starts, t = [], 0.0
    for _ in range(sessions):
        t += rng.expovariate(rate / TURNS)
        starts.append(t)
    think = [[rng.expovariate(1 / 5) for _ in range(TURNS)] for _ in range(sessions)]
    rows, samples = [], []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=600)) as s:
        await bench.idle(s)
        for port in bench.WORKERS.values():
            async with s.post(f"http://127.0.0.1:{port}/reset_prefix_cache") as r:
                assert r.status == 200
        warmed, _ = await bench.warm(s, shared, seed)
        await bench.idle(s)
        before = await bench.scrape(s)

        async def sampler():
            while True:
                samples.append(dict(t=time.monotonic(), **await bench.scrape(s)))
                await asyncio.sleep(0.5)
        sm = asyncio.create_task(sampler())
        t0 = time.monotonic() + 0.5

        async def chat(k):
            await asyncio.sleep(max(0, t0 + starts[k] - time.monotonic()))
            ids = shared
            for turn in range(TURNS):
                p = items[k * TURNS + turn]
                ids = ids + p["user"]
                r = await ask(s, ids, p["out"])
                rows.append(dict(rid=[k, turn], t_plan=r["t_sent"], prompt=len(ids), **{x: r[x] for x in ("worker", "t_sent", "t_first", "t_end", "err")}))
                if r["err"]:
                    return
                ids = ids + r["ids"] + bench.D["close"]
                await asyncio.sleep(think[k][turn])
        await asyncio.gather(*(chat(k) for k in range(sessions)))
        sm.cancel()
        after = await bench.scrape(s)
    return dict(seed=seed, arm="chats", n=len(rows), rate=rate, shared_len=len(shared), warmed=warmed, t0=t0, before=before, after=after, samples=samples, rows=rows)


def main(mode, rate, n, phase):
    try:
        bench.start_workers()
        for seed in bench.OFFSETS:
            for v in ("main", "fix") if seed % 2 else ("fix", "main"):
                bench.ROUTER = BIN[v]
                f = bench.RES / f"{phase}-{v}-s{seed}.json"
                if f.exists():
                    continue
                if mode == "first":
                    bench.run(f"{phase}-{v}", seed, "real", n, rate)
                    g = bench.RES / f"{phase}-{v}-real-s{seed}.json"
                    if g.exists():
                        g.rename(f)
                    continue
                r = bench.with_router(f"{phase}-{v}-s{seed}", lambda: chats(seed, rate, n))
                bad = [x["err"] for x in r["rows"] if x["err"]][:1]
                bad += [] if len(r["rows"]) == n * TURNS and r["warmed"] == sorted(bench.WORKERS) else [f"rows {len(r['rows'])} warmed {r['warmed']}"]
                bad += ["missing tokens"] if r["decisions"].get("missing_tokens") or not r["decisions"] else []
                bad += ["preemption"] if any(r["after"][w]["num_preemptions"] != r["before"][w]["num_preemptions"] for w in bench.WORKERS) else []
                r["invalid"] = bad
                json.dump(r, open(f if not bad else f.with_name(f.stem + f"-invalid-{time.strftime('%H%M%S')}.json"), "w"))
                bench.log(f.stem, bad or "ok", r["decisions"])
        bench.log(phase, "DONE")
    except Exception as e:
        bench.log("STOPPED", type(e).__name__, e)
        sys.exit(1)
    finally:
        for p in bench.procs[::-1]:
            bench.stop(p)


def report(phase, base=None):
    pct = lambda v, q: sorted(v)[min(len(v) - 1, int(len(v) * q))]
    out = {}
    for seed in bench.OFFSETS:
        limit = 0.4
        if base:
            u = json.load(open(bench.RES / f"{base}-unique-s{seed}.json"))
            limit = 5 * pct([x["t_first"] - x["t_plan"] for x in u["rows"]], .5)
        for v in BIN:
            f = bench.RES / f"{phase}-{v}-s{seed}.json"
            if not f.exists():
                print("MISSING", f.name)
                continue
            r = json.load(open(f))
            W = sorted(r["before"])
            ttft = [x["t_first"] - x["t_plan"] for x in r["rows"]]
            lo, hi = min(x["t_sent"] for x in r["rows"]), max(x["t_sent"] for x in r["rows"])
            inf = [[s[w]["num_requests_running"] + s[w]["num_requests_waiting"] for w in W] for s in r["samples"] if lo <= s["t"] <= hi]
            busy = [q for q in inf if sum(q)]
            d = lambda k: sum(r["after"][w][k] - r["before"][w][k] for w in W)
            o = out[seed, v] = dict(queued=sum(t > limit for t in ttft) / len(ttft), p50=pct(ttft, .5) * 1e3, p99=pct(ttft, .99) * 1e3, mean=sum(ttft) / len(ttft) * 1e3,
                                    maxmean=sum(max(q) * len(W) / sum(q) for q in busy) / len(busy), hit=d("prefix_cache_hits") / d("prefix_cache_queries"))
            extra = ""
            if r["arm"] == "chats":
                by = {tuple(x["rid"]): x["worker"] for x in r["rows"]}
                for t in (1, 2):
                    ks = [k for k, tt in by if tt == t]
                    o[f"same{t+1}"] = sum(by[k, t] == by[k, t - 1] for k in ks) / len(ks)
                extra = f" turn 2 same {o['same2']:.1%} turn 3 same {o['same3']:.1%}"
            print(f"{phase} s{seed} {v:<4} queued {o['queued']:>6.1%}  TTFT p50 {o['p50']:>5.0f} p99 {o['p99']:>7.0f} mean {o['mean']:>6.0f} ms  max/mean {o['maxmean']:.2f}  hit {o['hit']:.2%}{extra}  {r['decisions']}")
    seeds = [s for s in bench.OFFSETS if all((s, v) in out for v in BIN)]
    for v in BIN:
        print(f"== {phase} {v:<4} mean over {len(seeds)} seeds: " + ", ".join(
            f"{k} {sum(out[s, v][k] for s in seeds) / len(seeds):.4g}" for k in out[seeds[0], v]) + f"; median p99 {pct([out[s, v]['p99'] for s in seeds], .5):.0f} ms")
    print(f"== {phase} fix queues less in {sum(out[s, 'fix']['queued'] < out[s, 'main']['queued'] for s in seeds)}/{len(seeds)} seeds; "
          f"largest hit-rate drop {max(out[s, 'main']['hit'] - out[s, 'fix']['hit'] for s in seeds) * 100:.2f} points")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(*sys.argv[2:])
    else:
        main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
