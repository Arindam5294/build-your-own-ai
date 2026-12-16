
"""Active data labeling: keyword classifier with confidence + human queue routing."""
import numpy as np

KEYWORDS = {
 "tech": ["code","software","api","app","model","data","cloud"],
 "finance":["bank","loan","interest","invest","credit","money","stock"],
 "health": ["doctor","patient","clinic","drug","diet","therapy","heart"],
}
THRESH=0.6

def classify(text):
    low=text.lower(); scores={}
    for label, words in KEYWORDS.items():
        hits=sum(1 for w in words if w in low)
        scores[label]=hits/(hits+0.6)   # confidence in [0,1)
    best=max(scores, key=scores.get)
    return best, scores[best]

def label_items(items):
    labeled=[]; human=[]
    for it in items:
        lbl, conf = classify(it)
        if conf >= THRESH:
            labeled.append({"text":it,"label":lbl,"confidence":round(conf,3),"route":"auto"})
        else:
            human.append({"text":it,"label":None,"confidence":round(conf,3),"route":"human"})
    return labeled, human

def main():
    items=["build a rest api with python code","the bank approved my loan interest",
           "the patient needs a heart clinic","write software to analyze data cloud",
           "sunny day in the park" ,"not sure what this means here"]
    labeled, human = label_items(items)
    print("[43] auto-labeled=%d routed-to-human=%d"%(len(labeled),len(human)))
    for l in labeled: print("   ", l["route"], l["label"], l["text"][:30])
    assert len(labeled)==4 and len(human)==2
    assert all(l["label"] in KEYWORDS for l in labeled)
    return True

if __name__ == "__main__":
    main()
