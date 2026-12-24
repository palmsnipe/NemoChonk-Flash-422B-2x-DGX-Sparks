"""Local smoke and rollback checks. Run on an idle FITQ2 server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import time
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", help="API root, without /v1")
args = parser.parse_args()
base = args.base.rstrip("/")


def stats():
    with urlopen(base + "/metrics", timeout=15) as res:
        pairs = (line.split() for line in res.read().decode().splitlines() if line.startswith("tensorfold:"))
        return {p[0].split(":")[1]: int(float(p[1])) for p in pairs
                if p[0] in ("tensorfold:mtp_drafted_total", "tensorfold:mtp_accepted_total",
                            "tensorfold:requests_started_total")}


def generate(job):
    i, temp, text, proposal = job
    body = dict(model="dgx-spark", temperature=temp, seed=42+i, top_p=.95 if temp else 1,
                enable_thinking=False, max_tokens=64, messages=[dict(role="user", content=text)])
    if proposal:
        body["prediction"] = dict(type="content", content=proposal)
    req = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-type": "application/json"})
    with urlopen(req, timeout=180) as response:
        doc = json.load(response)
    return doc["choices"][0]["message"]["content"], doc["usage"]["completion_tokens"]


def wave(jobs, label):
    before = stats()
    start = time.monotonic()
    with ThreadPoolExecutor(len(jobs)) as pool:
        responses = list(pool.map(generate, jobs))
    elapsed = time.monotonic() - start
    after = stats()
    if after["requests_started_total"] - before["requests_started_total"] != len(jobs):
        raise RuntimeError("Other clients active during this wave")
    drafts = after["mtp_drafted_total"] - before["mtp_drafted_total"]
    accepted = after["mtp_accepted_total"] - before["mtp_accepted_total"]
    print(label, len(jobs), "temp", jobs[0][1], "drafts", drafts, "accepted", accepted,
          "aggregate tokens/s including prefill", round(sum(r[1] for r in responses)/elapsed, 2), flush=True)
    return [r[0] for r in responses], drafts, accepted


words = ("orange bean spark summer dream star autumn chair table season night morning tree "
         "cat dog train meadow spring afternoon rabbit flower").split()
for count in (1, 8):
    texts = [" ".join(random.Random(307+i).choices(words, k=80)) for i in range(count)]
    for t in (0, .6):
        jobs = [(i, t, f"Job {i}. Repeat this text verbatim without quotes, explanations or changes:\n{text}", None)
                for i, text in enumerate(texts)]
        outputs, drafted, accepted = wave(jobs, "copy")
        if not (0 < accepted <= drafted and all(out and text.startswith(out) for text, out in zip(texts, outputs))):
            raise RuntimeError("No verified continuation or incorrect copy")
        # Mix early and late rejection with correct proposals in the same wave.
        bad = []
        for i, _, prompt, _ in jobs:
            proposed = texts[i].split()
            if i % 4 != 3:
                proposed[1 + (i % 4)] = "mistake"
            bad.append((i, t, prompt, " ".join(proposed)))
        replay, drafted, accepted = wave(bad, "rollback")
        if drafted <= accepted or outputs != replay:
            raise RuntimeError("Expected rejection and identical output")
