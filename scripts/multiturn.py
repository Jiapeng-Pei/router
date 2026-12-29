"""multiturn.py: 3-turn chats, real router binaries, 4 EMULATED workers with a block cache that also holds generated tokens.

Each worker: 16 slots, FIFO, 27 ms per output token, uncached prompt tokens at 10,000/s, an unbounded cache of chained 64-token
blocks. A hit is capped at prompt length - 1. The client repeats the response tokens in the next turn. Time runs 4x faster.
"""
import asyncio, json, os, random, re, sys, time
import aiohttp
from aiohttp import web
import bench, emulate

BIN = {"main": "vllm-router-330558de", "fix": "vllm-router-final"}
SPEED, TPOT, SLOTS, FIRST, PREFILL, B, TURNS, N = 4, 0.027, 16, 0.05, 10000, 64, 3, 4


def response(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(1000, 100000) for _ in range(n)]


def blocks(ids):
    out, h = [], 0
    for i in range(0, len(ids) - B + 1, B):
        h = hash((h, tuple(ids[i:i + B])))
        out.append(h)
    return out


class Worker(emulate.Worker):
    def __init__(self, name):
        super().__init__(name)
        self.sem, self.cache = asyncio.Semaphore(SLOTS), set()

    async def completions(self, req):
        body = await req.json()
        ids, n = body["prompt"], body["max_tokens"]
        self.open += 1
        try:
            async with self.sem:
                hit = 0
                for h in blocks(ids[:-1]):
                    if h not in self.cache:
                        break
                    hit += B
                resp = web.StreamResponse(headers={"content-type": "text/event-stream", "x-bench-worker": f"{self.name},{hit},{(seed := random.getrandbits(48))}"})
                await resp.prepare(req)
                await asyncio.sleep((FIRST + (len(ids) - hit) / PREFILL) / SPEED)
                self.cache.update(blocks(ids))
                await resp.write(b'data: {"id":"x","object":"text_completion","choices":[{"index":0,"text":"a"}]}\n\n')
                await asyncio.sleep(n * TPOT / SPEED)
                self.cache.update(blocks((ids + response(seed, n))[:-1]))
                await resp.write(b'data: [DONE]\n\n')
            await resp.write_eof()
            return resp
        finally:
            self.open -= 1


async def run(version, seed, util, sessions, repeat=False):
    names = [f"w{i}" for i in range(N)]
    ports = {w: 8200 + i for i, w in enumerate(names)}
    workers = [Worker(w) for w in names]
    runners = [await w.start(ports[w.name]) for w in workers]
    router = bench.spawn([bench.ROOT / "bin" / BIN[version], "--host", "127.0.0.1", "--port", bench.RPORT, "--policy", "cache_aware",
                          "--prometheus-port", bench.PPORT, "--worker-urls", *(f"http://127.0.0.1:{p}" for p in ports.values())],
                         bench.RES / f"router-mt-{version}-s{seed}.log", dict(os.environ, NO_PROXY="127.0.0.1"))
    try:
        await asyncio.to_thread(bench.wait_up, f"http://127.0.0.1:{bench.RPORT}/readiness", router, 60)
        await asyncio.sleep(1)
        rng = random.Random(seed)
        items = rng.sample(bench.D["pool"], sessions * TURNS)
        if repeat:       # worst case: every opener is short and is used by two chats
            short = rng.sample([p for p in bench.D["pool"] if len(p["user"]) <= 20], sessions // 2)
            for k in range(sessions):
                items[k * TURNS] = short[k % len(short)]
        shared = bench.D["system"][:1024 + bench.OFFSETS[seed] - len(bench.D["close"])] + bench.D["close"]
        rate = util * N * SLOTS / (emulate.MEAN_OUT * TPOT) / TURNS * SPEED       # sessions per real second
        starts, t = [], 0.0
        for _ in range(sessions):
            t += rng.expovariate(rate)
            starts.append(t)
        think = [[rng.expovariate(1 / 5) / SPEED for _ in range(TURNS)] for _ in range(sessions)]
        rows = []
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
            warm = []
            for i in range(N):
                warm.append(asyncio.create_task(bench.one(s, "warm", shared + [rng.randrange(100000, 150000) for _ in range(2700)], 384)))
                await asyncio.sleep(0.1)
            assert len({r["worker"].split(",")[0] for r in await asyncio.gather(*warm)}) == N
            t0 = time.monotonic() + 0.3

            async def chat(k):
                await asyncio.sleep(max(0, t0 + starts[k] - time.monotonic()))
                ids, last = shared, None
                for turn in range(TURNS):
                    p = items[k * TURNS + turn]
                    ids = ids + p["user"]
                    r = await bench.one(s, (k, turn), ids, p["out"])
                    assert not r["err"] and r["t_first"], r
                    w, hit, answer = r["worker"].split(",")
                    rows.append(dict(turn=turn + 1, same=w == last, hit=int(hit), n=len(ids), ttft=(r["t_first"] - r["t_sent"]) * SPEED))
                    last, ids = w, ids + response(int(answer), p["out"]) + bench.D["close"]
                    await asyncio.sleep(think[k][turn])
            await asyncio.gather(*(chat(k) for k in range(sessions)))
        f = lambda sel: [r for r in rows if sel(r)]
        ttft = sorted(r["ttft"] for r in rows)
        t2, t3 = f(lambda r: r["turn"] == 2), f(lambda r: r["turn"] == 3)
        return dict(version=version, seed=seed, util=util, same2=sum(r["same"] for r in t2) / len(t2), same3=sum(r["same"] for r in t3) / len(t3),
                    hit=sum(r["hit"] for r in rows) / sum(r["n"] for r in rows), hit2=sum(r["hit"] for r in t2) / sum(r["n"] for r in t2),
                    queued=sum(v > 0.4 for v in ttft) / len(ttft), p99=ttft[int(len(ttft) * .99)])
    finally:
        await asyncio.to_thread(bench.stop, router)
        for r in runners:
            await r.cleanup()


if __name__ == "__main__":
    print("EMULATED workers, real router, 3-turn chats. queued = TTFT > 0.4 s; seconds are emulated.")
    all_rows = []
    for util, sessions, seeds, repeat in ((0.7, 600, (1, 3, 5), True),):
        rows = []
        for seed in seeds:
            order = list(BIN) if seed % 2 else list(BIN)[::-1]
            for v in order:
                r = asyncio.run(run(v, seed, util, sessions, repeat))
                rows.append(r)
                print(f"{'REPEATED OPENERS ' if repeat else ''}load {util:.0%} s{seed} {v:<8} turn 2 on same worker {r['same2']:>6.1%}  turn 3 {r['same3']:>6.1%}  hit rate {r['hit']:.1%} "
                      f"(turn 2 {r['hit2']:.1%})  queued {r['queued']:>5.1%}  p99 {r['p99']:.2f}s", flush=True)
        for v in BIN:
            x = [r for r in rows if r["version"] == v]
            m = lambda k: sum(r[k] for r in x) / len(x)
            print(f"== {'REPEATED OPENERS ' if repeat else ''}load {util:.0%} {v:<8} mean: turn 2 same {m('same2'):.1%}, turn 3 same {m('same3'):.1%}, hit rate {m('hit'):.2%}, turn 2 hit {m('hit2'):.2%}, "
                  f"queued {m('queued'):.1%}, p99 {m('p99'):.2f}s", flush=True)
        all_rows += rows
    json.dump(all_rows, open(bench.RES / "multiturn-repeated.json", "w"), indent=1)
