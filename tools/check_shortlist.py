"""Check that the full target can emit tokens the MTP head cannot propose."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import urllib.request

from bench import HTTP, metrics
from health import MODEL, validate

WORDS = ("Kubernetes", "SQLite", "Bangalore", "Espresso")


def post(base, path, **payload):
    request = urllib.request.Request(base + path, json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    with HTTP.open(request, timeout=60) as response:
        return json.load(response)


def check(base, word, temperature):
    phrase = " ".join([word] * 12)
    prompt = f"Copy this line exactly once. Return only the line, without quotes.\n{phrase}"
    response = post(base, "/v1/chat/completions", model=MODEL, enable_thinking=False,
                    messages=[dict(role="user", content=prompt)], temperature=temperature,
                    top_p=0.95, max_tokens=64, seed=4720)
    answer = response["choices"][0]["message"]["content"].strip()
    ids = post(base, "/tokenize", prompt=answer, add_special_tokens=False)["tokens"]
    outside = [i for i in ids if i >= 65536]
    if answer != phrase or len(outside) < 10:
        raise RuntimeError((word, answer, ids))
    return dict(word=word, outside=len(outside), ids=sorted(set(outside)))


def main(base):
    with HTTP.open(base + "/health", timeout=10) as r:
        validate(json.load(r), 1048576, idle=True)
    with ThreadPoolExecutor(4) as pool:
        for temperature in (0, .7):
            start = metrics(base)
            rows = list(pool.map(lambda w: check(base, w, temperature), WORDS))
            end = metrics(base)
            drafted = end.get("mtp_drafted_total", 0) - start.get("mtp_drafted_total", 0)
            if drafted <= 0 or end["requests_started_total"] - start["requests_started_total"] != 4:
                raise RuntimeError("Expected four isolated requests with active drafting")
            print(json.dumps(dict(temperature=temperature, drafted=drafted, results=rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8888")
    main(parser.parse_args().base.rstrip("/"))
