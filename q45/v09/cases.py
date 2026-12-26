"""Controlled two-Spark workloads. Run through q45/bench.py eight-v09."""


def copy_checks(bench, wave):
    for n in (5, 6, 7, 8):
        expected = [bench.filler(9050 + i, 64).strip() for i in range(n)]
        runs = []
        for i, text in enumerate(expected):
            # Keep the literal backslash-n used for the original captures.
            prompt = f"Dataset {n}-{i}. Reply only with the exact text inside <data> without tags.\\n<data>{text}</data>"
            runs.append(dict(bench.chat(prompt, 100), temperature=0.6, top_p=0.95, seed=650 + i))
        wave(f"copy-{n}", runs, expected)


def context_checks(bench, wave, target, widths, label):
    histories = [bench.history(i, target - 38) for i in range(max(widths))]
    wave(f"retrieve-{target}", [bench.chat(h, 16) for h in histories], bench.tickets)
    for i, h in enumerate(histories):
        h.extend([dict(role="assistant", content=bench.tickets[i]),
                  dict(role="user", content=bench.job("code", i % 4, i // 4))])
    wave(f"prime-{label}", [bench.chat(h, 4) for h in histories])
    for rep in range(3):
        for n in (widths if rep != 1 else widths[::-1]):
            wave(f"repeat-{label}-{n}-{rep}", [bench.chat(h, 96) for h in histories[:n]])


def run(bench, wave, suite):
    if suite == "checks":
        return copy_checks(bench, wave)
    if suite == "medium":
        return context_checks(bench, wave, 57344, (1, 2), "56k")

    def body(i, rep, sample=False):
        prompt = bench.job("code" if rep != 1 else "prose", i % 4, i // 4)
        return dict(bench.chat(prompt, 96), temperature=0.6 if sample else 0,
                    top_p=0.95 if sample else 1.0, seed=423 + i + rep * 8)

    widths = {"all": (1, 4, 5, 6, 7, 8), "short": (1, 4, 8), "wide": (5, 6, 7, 8)}.get(suite, ())
    for rep in range(3):
        for n in (widths if rep != 1 else widths[::-1]):
            bodies = [body(i, rep, True) for i in range(n)]
            wave(f"prime-sampled-{n}-{rep}", [dict(b, max_tokens=4) for b in bodies])
            wave(f"sampled-{n}-{rep}", bodies)
    for n in (1, 4, 5, 6, 7, 8):
        wave(f"greedy-{n}", [body(i, 0) for i in range(n)])
    if suite in ("all", "long", "short"):
        context_checks(bench, wave, 16384, (1, 4, 8), "long")
