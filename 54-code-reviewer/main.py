
from reviewer import CodeReviewer

def main():
    src = "import os\n\ndef f(x):\n    return y\n"
    for i in CodeReviewer().review_source(src):
        print(i)

if __name__ == "__main__":
    main()
