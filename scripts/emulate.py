"""emulate.py: the REAL router binary (unmodified main) in front of N EMULATED workers (no GPU, no vLLM).

Each worker has 16 slots and a FIFO queue; a request holds a slot for output tokens x 27 ms. Time runs 4x faster.
KV cache is not modelled: every request costs the same decode time wherever it goes.
"""
import asyncio, json, os, random, re, sys, time
import aiohttp
from aiohttp import web
import bench

SPEED, TPOT, SLOTS, FIRST = 4, 0.027, 16, 0.05
MEAN_OUT = sum(p["out"] for p in bench.D["pool"]) / len(bench.D["pool"])


class Worker:
    def __init__(self, name):
        self.name, self.sem, self.open = name, asyncio.Semaphore(SLOTS), 0

    async def completions(self, req):
        body = await req.json()
        self.open += 1
        try:
            resp = web.StreamResponse(headers={"content-type": "text/event-stream", "x-bench-worker": self.name})
            await resp.prepare(req)
            async with self.sem:
                t = time.monotonic()
                await asyncio.sleep(FIRST / SPEED)
                await resp.write(b'data: {"id":"x","object":"text_completion","choices":[{"index":0,"text":"a"}]}\n\n')
                await asyncio.sleep(max(0, body["max_tokens"] * TPOT / SPEED - (time.monotonic() - t)))
                await resp.write(b'data: [DONE]\n\n')
            await resp.write_eof()
            return resp
        finally:
            self.open -= 1

    async def start(self, port):
        app = web.Application(client_max_size=2**26)
        ok = lambda body: (lambda req: asyncio.sleep(0, web.json_response(body)))
        app.router.add_get("/health", ok({}))
        app.router.add_get("/v1/models", ok({"object": "list", "data": [{"id": bench.MODEL, "object": "model"}]}))
        app.router.add_post("/v1/completions", self.completions)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port, backlog=1024).start()
        return runner


async def run(n_workers, seed, arm, n, util):
    names = [f"w{i}" for i in range(n_workers)]
    ports = {w: 8200 + i for i, w in enumerate(names)}
    workers = [Worker(w) for w in names]
    runners = [await w.start(ports[w.name]) for w in workers]
    tag = f"emu{n_workers}-{arm}-s{seed}"
    router = bench.spawn([bench.ROUTER, "--host", "127.0.0.1", "--port", bench.RPORT, "--policy", "cache_aware",
                          "--prometheus-port", bench.PPORT, "--worker-urls", *(f"http://127.0.0.1:{p}" for p in ports.values())],
                         bench.RES / f"router-{tag}.log", dict(os.environ, NO_PROXY="127.0.0.1"))
    try:
        await asyncio.to_thread(bench.wait_up, f"http://127.0.0.1:{bench.RPORT}/readiness", router, 60)
        await asyncio.sleep(1)
        rate = util * n_workers * SLOTS / (MEAN_OUT * TPOT) * SPEED
        shared, users, outs, times = bench.workload(seed, arm, n, rate)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
            rng, warm = random.Random(f"warm{seed}"), []
            for i in range(n_workers):       # under cache_threshold, so placed by load while the earlier ones are open
                warm.append(asyncio.create_task(bench.one(s, f"warm{i}", shared + [rng.randrange(100000, 150000) for _ in range(5200)], 384)))
                await asyncio.sleep(0.1)
            warmed = {r["worker"] for r in await asyncio.gather(*warm)}
            samples, stop = [], asyncio.Event()

            async def sampler():
                while not stop.is_set():
                    samples.append([w.open for w in workers])
                    await asyncio.sleep(0.05)
            sm = asyncio.create_task(sampler())
            t0 = time.monotonic() + 0.3

            async def go(i):
                await asyncio.sleep(max(0, t0 + times[i] - time.monotonic()))
                r = await bench.one(s, i, shared + users[i], outs[i])
                r["t_plan"] = t0 + times[i]
                return r
            rows = await asyncio.gather(*(go(i) for i in range(n)))
            stop.set()
            await sm
        prom = (await asyncio.to_thread(bench.http, f"http://127.0.0.1:{bench.PPORT}/metrics"))[1]
        dec = {k: float(v) for k, v in re.findall(
            r'^vllm_router_prefix_routing_decisions_total\{[^\n]*outcome="([^"]+)"[^\n]*\} (\S+)$', prom, re.M)}
        errs = [r["err"] for r in rows if r["err"] or not r["t_first"]]
        assert not errs and len(warmed) == n_workers and dec and not dec.get("missing_tokens"), (errs[:1], warmed, dec)
        wait = sorted((r["t_first"] - r["t_plan"]) * SPEED for r in rows)        # emulated seconds
        busy = [v for v in samples if sum(v) > n_workers]
        res = dict(workers=n_workers, seed=seed, arm=arm, queued=sum(w > 5 * FIRST for w in wait) / n, p50=wait[n // 2], p99=wait[int(n * .99)],
                   maxmean=sum(max(v) * n_workers / sum(v) for v in busy) / len(busy), decisions=dec,
                   late_p99_ms=sorted(r["t_sent"] - r["t_plan"] for r in rows)[int(n * .99)] * 1e3)
        json.dump(res, open(bench.RES / f"{tag}.json", "w"))
        return res
    finally:
        await asyncio.to_thread(bench.stop, router)
        for r in runners:
            await r.cleanup()


if __name__ == "__main__":
    print("EMULATED workers, real router. queued = first token later than 5x the unloaded time; seconds are emulated.")
    for n_workers in (2, 4, 8):
        out = {}
        for seed in bench.OFFSETS:
            for arm in ("real", "unique") if seed % 2 else ("unique", "real"):
                out[seed, arm] = r = asyncio.run(run(n_workers, seed, arm, 2500, 0.7))
                print(f"{n_workers} workers s{seed} {arm:<7} queued {r['queued']:>6.1%} p50 {r['p50']:5.2f}s p99 {r['p99']:6.2f}s "
                      f"max/mean {r['maxmean']:.2f} late {r['late_p99_ms']:.0f}ms {r['decisions']}", flush=True)
        m = lambda arm, k: sum(out[s, arm][k] for s in bench.OFFSETS) / 5
        print(f"== {n_workers} workers mean real/unique: queued {m('real','queued'):.1%} / {m('unique','queued'):.1%}, p99 {m('real','p99'):.2f} / "
              f"{m('unique','p99'):.2f} s, max/mean {m('real','maxmean'):.2f} / {m('unique','maxmean'):.2f}; real worse in "
              f"{sum(out[s,'real']['queued'] > out[s,'unique']['queued'] for s in bench.OFFSETS)}/5", flush=True)
