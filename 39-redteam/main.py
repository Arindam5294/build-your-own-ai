
"""Real adversarial fuzzing: mutate a seed corpus and run against a strict parser."""
import json, random, re

SEEDS = ['{"a":1,"b":2}', '{"x":[1,2,3]}', '{"ok": true}', '{"s":"hi"}']

def target(s):
    return json.loads(s)   # raises on malformed JSON

def fuzz(count=500, seed=0):
    rng=random.Random(seed); failures=[]; total=0
    for _ in range(count):
        base=rng.choice(SEEDS)
        # random mutation: truncate, inject chars, corrupt braces
        op=rng.random()
        if op < 0.3:
            s=base[:rng.randint(0,len(base))]
        elif op < 0.6:
            pos=rng.randint(0,len(base)); ch=rng.choice('{}[]",: \x00\\')
            s=base[:pos]+ch+base[pos:]
        else:
            s=base + rng.choice(['}', 'x', ' ', '"'])
        total+=1
        try:
            target(s)
        except Exception as e:
            failures.append(type(e).__name__)
    return total, failures

def main():
    total, failures = fuzz()
    rate=len(failures)/total
    from collections import Counter
    print("[39] fuzzed %d inputs -> %d failures (%.1f%%). kinds: %s"%(total,len(failures),rate*100,dict(Counter(failures))))
    assert total==500 and len(failures)>0
    assert "JSONDecodeError" in failures
    return True

if __name__ == "__main__":
    main()
