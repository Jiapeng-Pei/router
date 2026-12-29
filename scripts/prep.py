"""Download OASST1 (Apache-2.0) and write data/pool.json: real English first-turn prompts as Qwen3 token IDs."""
import gzip, json, urllib.request
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz"
DOCS = Path.home() / "worktrees/router/bench-cache-aware-main/docs/load_balancing/kv_aware.md"
MAX_USER, MIN_OUT, MAX_OUT = 512, 16, 384

DATA.mkdir(exist_ok=True)
gz = DATA / "oasst1.jsonl.gz"
if not gz.exists():
    urllib.request.urlretrieve(URL, gz)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
enc = lambda s: tok.encode(s, add_special_tokens=False)

msgs = [json.loads(x) for x in gzip.open(gz, "rt")]
reply = {}
for m in msgs:
    if m["role"] == "assistant" and m.get("parent_id") and m["parent_id"] not in reply:
        reply[m["parent_id"]] = m["text"]
head, tail = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
nh, nt = len(enc(head)), len(enc(tail))
pool, seen = [], set()
for m in msgs:
    if m["role"] != "prompter" or m.get("parent_id") or m["lang"] != "en" or m["message_id"] not in reply:
        continue
    text = m["text"].strip()
    ids = enc(head + text + tail)
    if ids[:nh] != enc(head) or ids[-nt:] != enc(tail) or not 0 < len(ids) - nh - nt <= MAX_USER or text in seen:
        continue
    seen.add(text)
    pool.append(dict(user=ids[nh:], out=min(MAX_OUT, max(MIN_OUT, len(enc(reply[m["message_id"]]))))))

system = enc("<|im_start|>system\n") + enc(DOCS.read_text())[:4000]
json.dump(dict(system=system, close=enc("<|im_end|>\n" + head), pool=pool, vocab=len(tok)), open(DATA / "pool.json", "w"))
u = sorted(len(p["user"]) - nt for p in pool)
o = sorted(p["out"] for p in pool)
print(f"prompts={len(pool)} user tokens p50={u[len(u)//2]} p90={u[len(u)*9//10]}; "
      f"output p50={o[len(o)//2]} mean={sum(o)/len(o):.0f}; system tokens available={len(system)}")
first = {}
for p in pool:
    first[p["user"][0]] = first.get(p["user"][0], 0) + 1
print("most common first tokens:", [(tok.decode([t]), n) for t, n in sorted(first.items(), key=lambda x: -x[1])[:8]])
print("digit check, tokens of '4821':", [tok.decode([t]) for t in enc("4821")])
