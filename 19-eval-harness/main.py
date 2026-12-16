
"""A real evaluation harness: BLEU + ROUGE-L on real sentence pairs."""
import re, math

def tok(s): return re.findall(r"\b[a-z']+\b", s.lower())

def ngrams(toks, n):
    return [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]

def bleu(cand, ref, max_n=4):
    c, r = tok(cand), tok(ref)
    if not c: return 0.0
    prec=[]
    for n in range(1, max_n+1):
        cn, rn = ngrams(c,n), ngrams(r,n)
        if not cn: break
        counts={}
        for g in rn: counts[g]=counts.get(g,0)+1
        matches=0
        for g in cn:
            if counts.get(g,0)>0: matches+=1; counts[g]-=1
        prec.append(matches/len(cn))
    geo = math.exp(sum(math.log(max(p,1e-12)) for p in prec)/len(prec))
    bp = 1.0 if len(c)>=len(r) else math.exp(1-len(r)/len(c))
    return bp*geo

def lcs_len(a,b):
    m,n=len(a),len(b); dp=[[0]*(n+1) for _ in range(m+1)]
    for i in range(1,m+1):
        for j in range(1,n+1):
            if a[i-1]==b[j-1]: dp[i][j]=dp[i-1][j-1]+1
            else: dp[i][j]=max(dp[i-1][j],dp[i][j-1])
    return dp[m][n]

def rouge_l(cand, ref):
    c,r=tok(cand),tok(ref)
    if not c or not r: return 0.0
    L=lcs_len(c,r); p=L/len(c); rec=L/len(r)
    return 2*p*rec/(p+rec) if p+rec>0 else 0.0

def main():
    ref = "the quick brown fox jumps over the lazy dog"
    same = "the quick brown fox jumps over the lazy dog"
    near = "the quick brown fox jumps over a lazy dog"
    far  = "quantum computers encode information in qubits"
    br, bn, bf = bleu(same,ref), bleu(near,ref), bleu(far,ref)
    rr, rn, rf = rouge_l(same,ref), rouge_l(near,ref), rouge_l(far,ref)
    print("[19] BLEU  identical=%.3f near=%.3f far=%.3f"%(br,bn,bf))
    print("      ROUGE-L identical=%.3f near=%.3f far=%.3f"%(rr,rn,rf))
    assert br > 0.95 and bf < 0.3 and br > bn > bf
    assert rr > 0.95 and rf < 0.4 and rr > rn > rf
    return True

if __name__ == "__main__":
    main()
