"""bench.py calibrate | pilot RATE | full RATE N PHASE. See RULES.md. Only processes started here are ever stopped."""
import asyncio, json, os, random, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path
import aiohttp

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
VENV = Path.home() / "vllm-admission-bench/.venv/bin"
ROUTER = Path(os.environ.get("ROUTER_BIN", Path.home() / "worktrees/router/bench-cache-aware-main/target/release/vllm-router"))
MODEL = "Qwen/Qwen3-0.6B"
N_WORKERS = int(os.environ.get("BENCH_WORKERS", 2))
SLOTS = int(os.environ.get("BENCH_SLOTS", 16))
KV_GIB = float(os.environ.get("BENCH_KV_GIB", 1.25))
WORKERS = {"ABCDEFGH"[i]: 8101 + i for i in range(N_WORKERS)}
RPORT, PPORT = 30100, 29100
OFFSETS = {1: 6, 2: 19, 3: 32, 4: 45, 5: 58}
BASE = int(os.environ.get("BENCH_BASE", 2048))
D = json.load(open(ROOT / "data/pool.json"))
procs = []


def log(*a):
    line = time.strftime("%F %T ") + " ".join(map(str, a))
    print(line, flush=True)
    with open(RES / "orchestrator.log", "a") as f:
        f.write(line + "\n")


def spawn(cmd, out, env=None):
    p = subprocess.Popen([str(c) for c in cmd], stdout=open(out, "ab"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    procs.append(p)
    return p


def stop(p):
    if p in procs:
        procs.remove(p)
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def http(url, data=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=5) as r:
            return r.status, r.read().decode()
    except Exception as e:
        return getattr(e, "code", None), type(e).__name__


def wait_up(url, p, secs):
    for _ in range(secs * 2):
        if p.poll() is not None:
            raise RuntimeError(f"process exited {p.returncode} while waiting for {url}")
        if http(url)[0] == 200:
            return
        time.sleep(0.5)
    raise RuntimeError(f"timeout {url}")


def room():
    """Free GPU memory and free Windows memory, in GB. WSL's own number hides how little Windows has left."""
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    ram = subprocess.run(["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL)
    return int(gpu.stdout) / 1024, int(ram.stdout) / 2**20


def wsl_cache():
    """File cache WSL already took from Windows. New workers reuse it, so it counts as room before a start."""
    m = {x.split(":")[0]: int(x.split()[1]) for x in open("/proc/meminfo")}
    return (m["Cached"] + m["Buffers"] - m["Shmem"]) / 2**20


def need(gpu, ram, when, reuse=False):
    g, m = room()
    if reuse:
        c = wsl_cache()
        log(f"WSL file cache that workers can reuse: {c:.1f} GB, plus {m:.1f} GB free in Windows")
        m += c
    log(f"room {when}: GPU {g:.1f} GB, Windows RAM {m:.1f} GB free (need {gpu}, {ram})")
    if g < gpu or m < ram:
        raise RuntimeError(f"not enough room {when}")


def start_workers():
    if N_WORKERS > 2:
        for left in range(18, -1, -1):       # WSL hands memory back to Windows gradually after workers stop
            try:
                need(float(os.environ.get("BENCH_NEED_GPU", 9.5)), 15, "before start", reuse=True)
                break
            except RuntimeError:
                if not left:
                    raise
                time.sleep(10)
    for port in (*WORKERS.values(), RPORT, PPORT):
        if http(f"http://127.0.0.1:{port}/")[1] != "URLError":
            raise RuntimeError(f"port {port} in use")
    inc = Path.home() / ".cache/router796/pyheaders/root/usr/include"
    for name, port in WORKERS.items():
        env = dict(os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", VLLM_SERVER_DEV_MODE="1", BENCH_WORKER=name,
                   PYTHONPATH=str(ROOT / "scripts"), CPATH=f"{inc}/python3.12:{inc}", PATH=f"{VENV}:{os.environ['PATH']}")
        p = spawn([VENV / "vllm", "serve", MODEL, "--host", "127.0.0.1", "--port", port, "--max-model-len", int(os.environ.get("BENCH_MAX_LEN", 8192)),
                   "--max-num-seqs", SLOTS, "--max-num-batched-tokens", 2048, "--gpu-memory-utilization", 0.6 / N_WORKERS,
                   "--kv-cache-memory-bytes", int(KV_GIB * 2**30), "--enable-prefix-caching", "--enforce-eager",
                   "--api-server-count", 1, "--disable-uvicorn-access-log", "--middleware", "worker_tag.Middleware"],
                  RES / f"worker-{name}-{time.strftime('%H%M%S')}.log", env)
        wait_up(f"http://127.0.0.1:{port}/health", p, 300)
        log("worker", name, "up")
        if N_WORKERS > 2:
            need(1, 2, f"after worker {name}")


def workload(seed, arm, n, rate):
    rng = random.Random(seed)
    offset = OFFSETS.get(seed, 32)
    keep = BASE + offset - len(D["close"])
    shared = D["system"][:keep] + D["close"]
    assert len(shared) == BASE + offset
    items = rng.sample(D["pool"], n)
    t, times = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        times.append(t)
    uniq = rng.sample(range(1000, 100000), n)
    users = [[u, *p["user"][1:]] if arm == "unique" else p["user"] for u, p in zip(uniq, items)]
    return shared, users, [p["out"] for p in items], times


async def one(s, rid, prompt, out):
    r = dict(rid=rid, t_sent=time.monotonic(), worker=None, t_first=None, t_end=None, err=None)
    try:
        body = dict(model=MODEL, prompt=prompt, max_tokens=out, ignore_eos=True, temperature=0, stream=True)
        async with s.post(f"http://127.0.0.1:{RPORT}/v1/completions", json=body) as resp:
            r["worker"] = resp.headers.get("x-bench-worker")
            if resp.status != 200:
                r["err"] = f"{resp.status} {(await resp.text())[:200]}"
            async for line in resp.content:
                if line.startswith(b"data: {"):
                    if "error" in json.loads(line[6:]):
                        r["err"] = line.decode()[:200]
                    elif r["t_first"] is None:
                        r["t_first"] = time.monotonic()
    except Exception as e:
        r["err"] = f"{type(e).__name__}: {e}"[:200]
    r["t_end"] = time.monotonic()
    return r


def metric(text, name):
    return sum(float(x) for x in re.findall(rf"^{re.escape(name)}(?:_total)?(?:{{[^\n]*}})? (\S+)$", text, re.M))


async def scrape(s):
    out = {}
    for w, port in WORKERS.items():
        async with s.get(f"http://127.0.0.1:{port}/metrics") as r:
            t = await r.text()
        out[w] = {k: metric(t, "vllm:" + k) for k in
                  ("num_requests_running", "num_requests_waiting", "num_preemptions", "prefix_cache_hits", "prefix_cache_queries")}
    return out


async def idle(s):
    while any(m["num_requests_running"] + m["num_requests_waiting"] for m in (await scrape(s)).values()):
        await asyncio.sleep(0.5)


async def warm(s, shared, seed):
    """Long prompts keep the shared share under cache_threshold (0.3), so the router places them by load."""
    rng = random.Random(f"warm{seed}")
    tail, jobs = int(BASE * 2.54), []
    for i in range(N_WORKERS):
        p = shared + [rng.randrange(100000, 150000) for _ in range(tail)]
        jobs.append(asyncio.create_task(one(s, f"warm{i}", p, 64)))
        await asyncio.sleep(0.15)
    return sorted(g["worker"] or "?" for g in await asyncio.gather(*jobs)), None


async def measure(seed, arm, n, rate):
    shared, users, outs, times = workload(seed, arm, n, rate)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as s:
        await idle(s)
        for port in WORKERS.values():
            async with s.post(f"http://127.0.0.1:{port}/reset_prefix_cache") as r:
                assert r.status == 200, (r.status, await r.text())
        warmed, _ = await warm(s, shared, seed)
        await idle(s)
        before, samples = await scrape(s), []

        async def sampler():
            while True:
                t = time.monotonic()
                samples.append(dict(t=t, **await scrape(s)))
                await asyncio.sleep(max(0, 0.5 - (time.monotonic() - t)))
        sm = asyncio.create_task(sampler())
        t0 = time.monotonic() + 0.5

        async def go(i):
            await asyncio.sleep(max(0, t0 + times[i] - time.monotonic()))
            r = await one(s, i, shared + users[i], outs[i])
            r["t_plan"] = t0 + times[i]
            return r
        rows = await asyncio.gather(*(go(i) for i in range(n)))
        sm.cancel()
        after = await scrape(s)
    return dict(seed=seed, arm=arm, n=n, rate=rate, shared_len=len(shared), warmed=warmed, t0=t0,
                before=before, after=after, samples=samples, rows=rows)


def with_router(tag, fn):
    p = spawn([ROUTER, "--host", "127.0.0.1", "--port", RPORT, "--policy", "cache_aware", "--prometheus-port", PPORT,
               "--worker-urls", *(f"http://127.0.0.1:{x}" for x in WORKERS.values())], RES / f"router-{tag}.log",
              dict(os.environ, NO_PROXY="127.0.0.1"))
    try:
        wait_up(f"http://127.0.0.1:{RPORT}/readiness", p, 60)
        time.sleep(2)
        res = asyncio.run(fn())
        prom = http(f"http://127.0.0.1:{PPORT}/metrics")[1]
        res["decisions"] = {k: float(v) for k, v in re.findall(
            r'^vllm_router_prefix_routing_decisions_total\{[^\n]*outcome="([^"]+)"[^\n]*\} (\S+)$', prom, re.M)}
        return res
    finally:
        stop(p)


def run(phase, seed, arm, n, rate):
    tag = f"{phase}-{arm}-s{seed}"
    f = RES / f"{tag}.json"
    if f.exists():
        return
    r = with_router(tag, lambda: measure(seed, arm, n, rate))
    bad = []
    errs = [x["err"] for x in r["rows"] if x["err"] or not x["t_first"] or not x["worker"]]
    if errs:
        bad.append(f"{len(errs)} failed: {errs[0]}")
    if r["warmed"] != sorted(WORKERS):
        bad.append(f"warmed {r['warmed']}")
    if r["decisions"].get("missing_tokens") or not r["decisions"]:
        bad.append(f"decisions {r['decisions']}")
    if any(r["after"][w]["num_preemptions"] != r["before"][w]["num_preemptions"] for w in WORKERS):
        bad.append("preemption")
    r["invalid"] = bad
    f = f if not bad else RES / f"{tag}-invalid-{time.strftime('%H%M%S')}.json"
    json.dump(r, open(f, "w"))
    ttft = sorted(x["t_first"] - x["t_plan"] for x in r["rows"] if x["t_first"])
    share = "/".join(str(sum(x["worker"] == w for x in r["rows"])) for w in WORKERS)
    log(tag, "INVALID " + str(bad) if bad else "ok", f"sent={share} TTFT p50={ttft[len(ttft)//2]*1e3:.0f} "
        f"p99={ttft[int(len(ttft)*.99)]*1e3:.0f} ms max_wait={max(sum(x[w]['num_requests_waiting'] for w in WORKERS) for x in r['samples']):.0f}",
        r["decisions"])


async def closed(conc, secs):
    shared, users, outs, _ = workload(99, "unique", 3000, 1)
    done, it = [], iter(range(3000))
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        await warm(s, shared, 99)
        t0 = time.monotonic()

        async def w():
            for i in it:
                if time.monotonic() - t0 > secs:
                    return
                r = await one(s, i, shared + users[i], outs[i])
                assert not r["err"], r
                done.append(r["t_end"] - t0)
        await asyncio.gather(*(w() for _ in range(conc)))
    skip = secs * 0.2
    return dict(conc=conc, req_s=sum(skip < t <= secs for t in done) / (secs - skip))


def main():
    RES.mkdir(exist_ok=True)
    try:
        start_workers()
        if sys.argv[1] == "calibrate":
            for i in range(2):
                r = with_router(f"calib{N_WORKERS}w-{i}", lambda: closed(32, 60))
                log("calibrate", json.dumps(r))
        elif sys.argv[1] == "check":
            pass
        elif sys.argv[1] == "pilot":
            for arm in ("real", "unique"):
                run("pilot", 3, arm, 300, float(sys.argv[2]))
        elif sys.argv[1] == "full":
            for seed in OFFSETS:
                for arm in ("real", "unique") if seed % 2 else ("unique", "real"):
                    run(sys.argv[4], seed, arm, int(sys.argv[3]), float(sys.argv[2]))
        log(sys.argv[1], "DONE")
    except Exception as e:
        log("STOPPED", type(e).__name__, e)
        sys.exit(1)
    finally:
        for p in procs[::-1]:
            stop(p)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
