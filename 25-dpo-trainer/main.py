
"""Real Direct Preference Optimization (DPO) on a small SFT-style policy."""
import os,sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meg import Tensor, sigmoid, log, log_softmax

BETA=1.0
REF=np.array([0.6, 1.0, 0.4])   # reference policy logits over responses A,B,C

def dpo_loss(theta, chosen, rejected, beta=BETA):
    lp=log_softmax(theta)
    lpr_np = REF - np.max(REF)
    lpr = lpr_np - np.log(np.exp(lpr_np).sum())
    log_pi_c = lp[chosen]; log_pi_r = lp[rejected]
    log_ref_c = float(lpr[chosen]); log_ref_r = float(lpr[rejected])
    margin = (log_pi_c - log_pi_r) - (log_ref_c - log_ref_r)
    return -log(sigmoid(beta*margin))

def main():
    theta=Tensor(np.array([0.6,1.0,0.4]))     # start at reference
    chosen, rejected = 1, 0                    # prefer B over A
    lp0=log_softmax(theta).data
    margin0=float((lp0[chosen]-lp0[rejected]) - ((REF[chosen]-np.max(REF))-(REF[rejected]-np.max(REF))))
    for it in range(200):
        loss=dpo_loss(theta, chosen, rejected)
        theta.grad=None
        loss.backward()
        theta.data -= 0.1*theta.grad
    lp1=log_softmax(theta).data
    margin1=float(lp1[chosen]-lp1[rejected])
    print("[25] prob_margin(chosen-rejected): %.4f -> %.4f"%(margin0,margin1))
    assert margin1 > margin0 + 0.5
    assert lp1[chosen] > lp1[rejected]
    return True

if __name__ == "__main__":
    main()
