"""Shared vocabulary for the synthetic memory benchmark.

Layout (ids are contiguous):
    PAD, BOS, WRITE, QUERY, FILL_0..FILL_{n_fill-1}, K_0..K_{n_keys-1}, V_0..V_{n_values-1}
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Vocab:
    n_keys: int = 24
    n_values: int = 16
    n_fill: int = 8

    PAD: int = 0
    BOS: int = 1
    WRITE: int = 2
    QUERY: int = 3

    @property
    def fill0(self) -> int:
        return 4

    @property
    def key0(self) -> int:
        return self.fill0 + self.n_fill

    @property
    def value0(self) -> int:
        return self.key0 + self.n_keys

    @property
    def size(self) -> int:
        return self.value0 + self.n_values

    def key(self, i: int) -> int:
        assert 0 <= i < self.n_keys
        return self.key0 + i

    def value(self, i: int) -> int:
        assert 0 <= i < self.n_values
        return self.value0 + i

    def fill(self, i: int) -> int:
        assert 0 <= i < self.n_fill
        return self.fill0 + i

    def is_value(self, tok: int) -> bool:
        return self.value0 <= tok < self.value0 + self.n_values

    def value_index(self, tok: int) -> int:
        return tok - self.value0

    def key_index(self, tok: int) -> int:
        return tok - self.key0

    def decode(self, toks) -> str:
        out = []
        for t in toks:
            t = int(t)
            if t == self.PAD:
                out.append("_")
            elif t == self.BOS:
                out.append("<s>")
            elif t == self.WRITE:
                out.append("W")
            elif t == self.QUERY:
                out.append("Q")
            elif t < self.key0:
                out.append(f"f{t - self.fill0}")
            elif t < self.value0:
                out.append(f"K{t - self.key0}")
            else:
                out.append(f"v{t - self.value0}")
        return " ".join(out)
