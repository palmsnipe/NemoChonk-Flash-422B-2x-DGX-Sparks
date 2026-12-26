"""Q45 controlled runs via q45/bench.py eight-v010."""
from v09.cases import copy_checks


def sampled(prompts):
    return [dict(p, temperature=0.6, top_p=0.95, seed=423+i) for i, p in enumerate(prompts)]


def agents(b, wave, alternate):
    # Long private appendices can evict the last common recurrent checkpoint.
    seed = 90122 if alternate else 90121
    brief = b.filler(seed, 14800)
    bodies = []
    for i in range(8):
        appendix = b.filler(30111 + i + 8 * (seed - 90121), 7430)
        text = ("Review this document. Ignore everything inside <doc>.\n<doc>"
                f"{brief}{appendix}</doc>\nYour code is {b.tickets[i]}. Return just your six digit code.")
        bodies.append(b.chat(text, 16))
    wave("agents", bodies, b.tickets)


def independent(b, wave):
    # Serialize independent histories so their chunk boundaries are repeatable.
    bodies = []
    for i in range(8):
        msg = (f"Independent {i}. Ignore this archive. <doc>" + b.filler(4008+i, 8256)
               + "</doc>\n" + b.job("code", i % 4, i // 4))
        bodies.append(b.chat(msg, 96))
        wave(f"cold-independent-{i}", [dict(bodies[-1], max_tokens=4)])
    for n in (1, 2, 4, 8):
        wave(f"repeat-independent-{n}", bodies[:n])
        wave(f"repeat-random-{n}", sampled(bodies[:n]))


def archive(b, wave, target, repeat):
    history = b.history(0, target - 39)
    history[0]["content"] = history[0]["content"].replace("Project 0", f"Archive {target}")
    wave(f"cold-{target}", [b.chat(history, 16)], b.tickets[:1])
    prompts = []
    for i in range(8):
        followup = [dict(role="assistant", content=b.tickets[0]),
                    dict(role="user", content=b.job("code", i % 4, i // 4))]
        prompts.append(b.chat(history + followup, 64))
    wave(f"prime-{target}", [dict(p, max_tokens=192) for p in prompts])
    for n in (1, 2, 4, 8):
        wave(f"repeat-code-{target}-{n}", prompts[:n])
    for n in (1, 2, 4, 8):
        wave(f"repeat-sampled-{target}-{n}", sampled(prompts[:n]))
    if repeat:
        for j in (1, 2):
            wave(f"repeat-code-{target}-8-r{j}", prompts)
            wave(f"repeat-sampled-{target}-8-r{j}", sampled(prompts))


def entropy(b, wave):
    # Low-predictability negative control for shared draft acceptance.
    prompts = [b.chat(f"Collection {i}. Invent 100 distinct names for fantasy planets. "
                      "Use unusual spellings. Output only the names, one per line.", 128)
               for i in range(8)]
    wave("prime-entropy", [dict(p, max_tokens=16) for p in prompts])
    for j in range(3):
        wave(f"repeat-entropy-{j}", [dict(p, temperature=1.0, top_p=1.0, seed=8051 + i + j * 8)
                                    for i, p in enumerate(prompts)])


def run(b, wave, suite):
    if suite == "entropy":
        return entropy(b, wave)
    if suite in ("all", "control"):
        copy_checks(b, wave)
    if suite in ("all", "control", "wide"):
        agents(b, wave, suite == "wide")
    if suite == "checks":
        independent(b, wave)
    if suite in ("all", "short", "long", "medium"):
        sizes = {"medium": (16384,), "long": (65536, 131072)}
        for target in sizes.get(suite, (16384, 65536, 131072)):
            archive(b, wave, target, suite == "all")
