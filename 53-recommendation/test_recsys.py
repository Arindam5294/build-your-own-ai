import torch
from recsys import make_data, make_positives, train_ranking, recommend_topk

def _setup():
    U, I, scores = make_data()
    pos = make_positives(scores)
    m = train_ranking(pos, U.size(0), I.size(0), epochs=250)
    return U, I, scores, m

def test_recommend_topk_distinct():
    U, I, scores, m = _setup()
    recs = recommend_topk(m, 0, k=5, n_items=I.size(0))
    assert len(recs) == 5 and len(set(recs)) == 5

def test_recall_at_k():
    U, I, scores, m = _setup()
    hits = 0; total = 0
    for user in range(10):
        ground = scores[user].topk(5).indices.tolist()
        recs = recommend_topk(m, user, k=5, n_items=I.size(0))
        hits += len(set(ground) & set(recs)); total += 5
    assert hits / total > 0.4

def test_known_liked_item_ranked_high():
    U, I, scores, m = _setup()
    fav = scores[0].topk(1).indices.item()
    recs = recommend_topk(m, 0, k=50, n_items=I.size(0))
    assert fav in recs
