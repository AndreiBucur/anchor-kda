"""Run directly with Python. Compares every result against an exhaustive oracle."""

import numpy as np
from rescan import exact


def test_exact():
    rng = np.random.default_rng(216)
    train = rng.integers(0, 65536, 2000, dtype=np.uint16)
    query = rng.integers(0, 65536, 16385, dtype=np.uint16)
    # First/last train offsets, first/last query offsets, repeated query,
    # repeated training window, unaligned exact-length match inside the tail.
    train[601:730] = train[:129]
    query[:129] = train[:129]
    query[319:448] = train[:129]
    query[15889:16018] = train[931:1060]
    query[-129:] = train[-129:]
    oracle = {}
    for i in range(len(train) - 128):
        oracle.setdefault(train[i : i + 129].tobytes(), i)
    expected = [oracle.get(query[i : i + 129].tobytes(), -1) for i in range(len(query))]
    np.testing.assert_array_equal(exact(train, query), expected)


if __name__ == "__main__":
    test_exact()
    print("All exact-window offsets match brute force")
