# 20 LLM judge
A learned LLM-as-a-judge model: answers are featurized (token overlap, recall,
length fidelity) and a **logistic-regression preference model is trained** on
preference pairs, then used to score/rank candidate answers.
Run: `python 20-llm-judge/main.py`
