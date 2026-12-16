
import torch
from distill import make_blob_data, MLP, train_teacher, distill, accuracy

def test_teacher_learns():
    X, y = make_blob_data()
    t = train_teacher(X, y, steps=400)
    assert accuracy(t, X, y) > 0.9

def test_student_distilled_learns():
    X, y = make_blob_data()
    t = train_teacher(X, y, steps=400)
    s = MLP(8)
    distill(s, t, X, y, steps=400)
    assert accuracy(s, X, y) > 0.8

def test_student_matches_teacher_logits():
    X, y = make_blob_data()
    t = train_teacher(X, y, steps=300)
    s = MLP(8)
    with torch.no_grad():
        before = (s(X) - t(X)).abs().mean().item()
    distill(s, t, X, y, steps=400)
    with torch.no_grad():
        after = (s(X) - t(X)).abs().mean().item()
    assert after < before
