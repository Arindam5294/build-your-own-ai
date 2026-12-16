import numpy as np

def speculative_decode(draft, target, prompt, gamma=4, vocab=100):
    out = list(prompt)
    while True:
        # draft proposes gamma tokens
        draft_tokens = draft.sample(out, gamma)
        # target verifies in parallel
        accept = target.verify(out, draft_tokens)
        out.extend(draft_tokens[:accept])
        if accept < gamma:
            # fallback to target token
            out.append(target.argmax(out))
            break
        if len(out) > 50: break
    return out

class Draft:  # small/fast
    def sample(self, ctx, n): return [hash(str(ctx)) % 50 for _ in range(n)]
class Target:  # big/slow
    def verify(self, ctx, toks): return max(0, 2)
    def argmax(self, ctx): return 1

if __name__ == "__main__":
    print("speculative:", speculative_decode(Draft(), Target(), [0]))
