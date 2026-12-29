"""cache_aware: one extra matching token sends every request to the busy worker while an equally cached worker is idle.
The router is real. The two workers are fake HTTP servers that keep requests open. Standard library only, no GPU.
Usage: python repro.py PATH_TO_VLLM_ROUTER"""
import http.server, json, random, socket, subprocess, sys, threading, time, urllib.request

SHARED = [11] * 1024                      # 16 full 64-token blocks, cached on both workers
rng = random.Random(0)
release = threading.Event()


class Worker(http.server.BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"object": "list", "data": [{"id": "m", "object": "model"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.server.open += 1
        release.wait(60)
        self.reply({"id": "x", "object": "text_completion", "created": 0, "model": "m",
                    "choices": [{"index": 0, "text": "", "finish_reason": "length", "logprobs": None}]})

    def log_message(self, *args):
        pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(prompt):
    body = json.dumps({"model": "m", "prompt": prompt, "max_tokens": 1}).encode()
    urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", body, {"content-type": "application/json"}), timeout=90).read()


def send_and_hold(prompts):
    """Send one after another, keep all of them open, return how many each worker got."""
    release.clear()
    for w in workers:
        w.open = 0
    threads = [threading.Thread(target=post, args=(p,)) for p in prompts]
    for i, t in enumerate(threads):
        t.start()
        while sum(w.open for w in workers) <= i:
            time.sleep(0.005)
    counts = [w.open for w in workers]
    release.set()
    for t in threads:
        t.join()
    time.sleep(0.5)
    return counts


workers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), Worker) for _ in range(2)]
for w in workers:
    w.open = 0
    threading.Thread(target=w.serve_forever, daemon=True).start()
port = free_port()
url = f"http://127.0.0.1:{port}"
router = subprocess.Popen([sys.argv[1], "--policy", "cache_aware", "--host", "127.0.0.1", "--port", str(port),
                           "--prometheus-port", str(free_port()), "--worker-urls",
                           *(f"http://127.0.0.1:{w.server_port}" for w in workers)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(url + "/readiness", timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    # The shared part is under cache_threshold (0.3) here, so these two go by load, one to each worker.
    tail = lambda n: [rng.randrange(1000, 100000) for _ in range(n)]
    print("warm-up, shared prefix on both workers:     ", send_and_hold([SHARED + tail(3000) for _ in range(2)]))
    first = rng.sample(range(1000, 100000), 20)
    print("20 prompts, first user token all different: ", send_and_hold([SHARED + [t] + tail(30) for t in first]))
    print("20 prompts, first user token the same:      ", send_and_hold([SHARED + [7] + tail(30) for _ in range(20)]))
finally:
    release.set()
    router.terminate()
    router.wait()
