# 02 BPE tokenizer
A **real Byte-Pair-Encoding tokenizer** implemented from scratch. pure Python:
train on a corpus (word frequencies), greedily merge the most frequent adjacent
character pairs into new sub-word tokens, then encode/decode with a learned
sub-word vocabulary. No external libraries needed.
- Test proves `decode(encode(word)) == word` for every word.
Run: `python 02-bpe-tokenizer/main.py`
