"""Eight sampled trace questions. Compare printed values without executing model output."""
import argparse
import concurrent.futures
import json
import sys
import threading
import urllib.request

CASES = (
    ("print(list(range(2, 12, 3)))", [2, 5, 8, 11]),
    ("print([v * v for v in range(6) if v % 2])", [1, 9, 25]),
    ("a = [2, 4, 6]; b = a; b[1] += 3; print(a)", [2, 7, 6]),
    ("print([i for i, v in enumerate([5, 2, 5, 3, 5]) if v == 5])", [0, 2, 4]),
    ("a = [2, 3, 1, 3, 2]; print(list(dict.fromkeys(a)))", [2, 3, 1]),
    ("print([9, 7, 5, 3, 1][::-2])", [1, 5, 9]),
    ("print([a+b for a,b in zip([1,3,5], [4,6])])", [5, 9]),
    ("a = [1, 2, 3]; a.insert(1, a.pop()); print(a)", [1, 3, 2]),
)


def check(i):
    code, expected = CASES[i]
    instruction = "Return only the JSON array."
    if typed:
        instruction = "Return the printed list as a JSON array of integers. No strings or extra nesting."
    question = f"Task {i}. What does this Python 3 program print? {instruction}\n{code}"
    payload = dict(model=health["model"], messages=[dict(role="user", content=question)],
                   temperature=0.6, top_p=0.95, seed=10101 + i, reasoning_effort="none", max_tokens=48)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    barrier.wait(15)
    with urllib.request.urlopen(req, timeout=90) as response:
        c = json.load(response)["choices"][0]
    try:
        result = json.loads(c["message"]["content"])
    except (TypeError, ValueError):
        return False
    return (c["finish_reason"] == "stop" and result == expected
            and all(type(v) is int for v in result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--typed", action="store_true", help="Explicitly require an array of integers")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    typed = args.typed
    with urllib.request.urlopen(url + "/health", timeout=10) as response:
        health = json.load(response)
    if health["requests_running"] or health["requests_waiting"] or health["lanes"] != 8:
        raise SystemExit("Needs an idle eight-session server")
    barrier = threading.Barrier(8)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(check, range(8)))
    print(f"Python trace answers {sum(results)}/8. Missed indices {[i for i, ok in enumerate(results) if not ok]}")
    sys.exit(int(not all(results)))
