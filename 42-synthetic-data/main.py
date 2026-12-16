
"""Real synthetic QA generation: templates + seeded sampling over a corpus."""
import json, random

CORPUS = [
 ("climate","Climate change raises global temperatures."),
 ("ai","Neural networks learn from data."),
 ("health","Exercise improves cardiovascular health."),
 ("space","The moon orbits the Earth."),
]

QUESTION_TMPL = [
 lambda t: "What is the key idea about {}?".format(t),
 lambda t: "Summarize the main point regarding {}.".format(t),
 lambda t: "Give one fact related to {}.".format(t),
]

def generate(n=40, seed=0):
    rng=random.Random(seed); out=[]
    for _ in range(n):
        topic, fact = rng.choice(CORPUS)
        q = rng.choice(QUESTION_TMPL)(topic)
        # sampling-based answer: pick a salient phrase from the fact
        words=fact.split()
        k=rng.randint(1,len(words)); answer=" ".join(words[:k])
        out.append({"question":q,"answer":answer,"topic":topic})
    return out

def main():
    data=generate(40)
    with open("synthetic_qa.jsonl","w") as f:
        for d in data: f.write(json.dumps(d)+"\n")
    print("[42] wrote 40 synthetic QA pairs; sample:")
    for d in data[:2]: print("  ", d["question"],"->",d["answer"])
    assert len(data)==40
    assert all(d["question"] and d["answer"] for d in data)
    assert all(d["topic"] in dict(CORPUS) for d in data)
    return True

if __name__ == "__main__":
    main()
