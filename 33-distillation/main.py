
import torch
from distill import make_blob_data, MLP, train_teacher, distill, accuracy

def main():
    X, y = make_blob_data()
    teacher = train_teacher(X, y)
    student = MLP(16)
    distill(student, teacher, X, y)
    print("teacher acc", accuracy(teacher, X, y), "student acc", accuracy(student, X, y))

if __name__ == "__main__":
    main()
