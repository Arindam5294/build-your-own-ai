# 31 Speculative decoding
Real speculative decoding verification: a fast **draft model proposes a token**, the
target model verifies it (accept with probability `min(1, p/q)`), and on rejection
we resample from the adjusted residual distribution. Measures acceptance rate for a
good vs a bad draft.
Run: `python 31-speculative-decoding/main.py`
