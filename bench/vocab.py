"""Shared universal token vocabulary across all benchmark pillars.

Every architecture operates on the exact same compact symbol stream (V = 128),
preventing task-specific input feature engineering or oracle cheating.
"""

VOCAB_SIZE = 128

# Special control tokens: 0..7
PAD = 0
BOS = 1
EOS = 2
SEP = 3
QUERY = 4
FEEDBACK = 5
OK_TOK = 6
ERR_TOK = 7

# Keys / Registers / Line indices: 8..39 (32 symbols)
KEY_BASE = 8
NUM_KEYS = 32

# Values / Numeric states / Answers: 40..71 (32 symbols)
VAL_BASE = 40
NUM_VALS = 32

# Opcodes / Computer-Use Actions: 72..103 (32 symbols)
OP_BASE = 72
NUM_OPS = 32

# Extra structured symbols (UI views, components, faults, distractors): 104..127 (24 symbols)
SYM_BASE = 104
NUM_SYMS = 24


def key_tok(i: int) -> int:
    assert 0 <= i < NUM_KEYS, f"key index out of range: {i}"
    return KEY_BASE + i


def val_tok(i: int) -> int:
    assert 0 <= i < NUM_VALS, f"val index out of range: {i}"
    return VAL_BASE + i


def op_tok(i: int) -> int:
    assert 0 <= i < NUM_OPS, f"op index out of range: {i}"
    return OP_BASE + i


def sym_tok(i: int) -> int:
    assert 0 <= i < NUM_SYMS, f"sym index out of range: {i}"
    return SYM_BASE + i
