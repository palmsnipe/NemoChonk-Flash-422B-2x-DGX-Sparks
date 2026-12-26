"""Probe public OpenAI-compatible settings without retaining reasoning text."""
import json
import sys
import time
import urllib.request as http


def probe(base, model, task, answer, index, mode):
    payload = dict(
        model=model,
        messages=[dict(role="user", content="Only reply with the decimal integer, without other text. " + task)],
        reasoning_effort=mode, temperature=0, max_tokens=512,
    )
    req = http.Request(base + "/v1/chat/completions", json.dumps(payload).encode(),
                       {"Content-Type": "application/json"})
    start = time.monotonic()
    with http.urlopen(req, timeout=90) as res:
        data = json.load(res)
    choice = data["choices"][0]
    message = choice["message"]
    usage = data["usage"]
    return dict(
        task=index, mode=mode, correct=(message.get("content") or "").strip() == answer,
        thinking=bool(message.get("reasoning_content")), prompt=usage["prompt_tokens"],
        out=usage["completion_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"],
        end=choice["finish_reason"], elapsed=round(time.monotonic() - start, 3),
    )


def main(base):
    with http.urlopen(base + "/health", timeout=10) as res:
        state = json.load(res)
    if state["lanes"] != 8 or state["requests_running"] or state["requests_waiting"]:
        sys.exit("Expected an idle eight-slot server")
    tasks = [("What is 3 plus 4?", "7"), ("What is 17 times 23?", "391"),
             ("How many distinct letters are in BANANA?", "3")]
    failures = 0
    for i, (task, answer) in enumerate(tasks):
        for mode in ("none", "low", "high", "max", "low"):
            result = probe(base, state["model"], task, answer, i, mode)
            print(json.dumps(result), flush=True)
            if not result["correct"] or result["thinking"] != (mode != "none") or result["end"] != "stop":
                failures += 1
    if failures:
        sys.exit(f"{failures} incorrect answers, wrong thinking states or incomplete replies")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
