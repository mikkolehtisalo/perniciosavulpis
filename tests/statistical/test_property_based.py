"""
test_property_based.py

Property-based tests for the arithmetic coder using Hypothesis.
Explores three hand-crafted families of tricky distributions — the kind
that expose 'works for normal cases, breaks for edge cases' bugs in E1/E2/E3
renormalisation — plus one family of completely arbitrary distributions.

  1. near_degenerate      — one symbol at probability 1−ε (ε ∈ [0, 1/3])
  2. two_symbol           — all mass on exactly two adjacent symbols, split varied
  3. binary_boundary      — cumfreq boundaries aligned to exact powers of 2,
                            stressing the E1/E2 threshold (2^25) and the E3
                            midpoint band (2^24 … 3·2^24)
  4. arbitrary            — completely random valid cumfreq tables

For each generated distribution the test asserts:
  - No crash in the C AC decoder (clean subprocess exit)
  - Every emitted symbol index is in [0, n_symbols)
  - Distribution-specific sanity checks where statistically safe
"""

import numpy as np
import pytest
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st
import cli_driver

PV_AC_FREQ_TOTAL = 1 << 26    # must match PV_AC_PRECISION in arithmetic_coder.h

_CT_SEED = 0xBADC0FFEE0DDF00D
_N_CT    = 512                 # bytes of ciphertext per example


def _ciphertext(extra_seed: int) -> bytes:
    rng = np.random.default_rng([_CT_SEED, extra_seed])
    return rng.integers(0, 256, size=_N_CT, dtype=np.uint8).tobytes()


def _cumfreq(freqs: list[int]) -> list[int]:
    total = sum(freqs)
    assert total == PV_AC_FREQ_TOTAL, f"freq sum {total} != {PV_AC_FREQ_TOTAL}"
    cum = [0]
    for f in freqs:
        cum.append(cum[-1] + f)
    return cum


def _check(syms: list[int], n: int, label: str = "") -> None:
    assert syms, f"{label}: no symbols decoded"
    bad = [s for s in syms if not (0 <= s < n)]
    assert not bad, f"{label}: out-of-range symbols {bad[:5]!r} (n={n})"


# ---------------------------------------------------------------------------
# 1. Near-degenerate: one dominant symbol at ≥ 2/3 of total mass
# ---------------------------------------------------------------------------

@given(
    n_others=st.integers(min_value=1, max_value=15),
    dominant_slots=st.integers(
        min_value=PV_AC_FREQ_TOTAL * 2 // 3,
        max_value=PV_AC_FREQ_TOTAL - 1,
    ),
    ct_seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
def test_near_degenerate(n_others, dominant_slots, ct_seed):
    """
    Symbol 0 holds dominant_slots out of PV_AC_FREQ_TOTAL (≥ 2/3).
    The remaining n_others symbols share the rest as evenly as possible.
    Because dominant ≥ 2/3 of total mass, it must appear in the majority.
    """
    remaining = PV_AC_FREQ_TOTAL - dominant_slots
    assume(remaining >= n_others)
    base  = remaining // n_others
    assume(base >= 1)
    extra = remaining % n_others

    freqs = [dominant_slots] + [
        base + (1 if i < extra else 0) for i in range(n_others)
    ]
    n    = len(freqs)
    syms = cli_driver.stat_encode(_cumfreq(freqs), _ciphertext(ct_seed))
    _check(syms, n, "near_degenerate")

    # dominant holds ≥ 2/3 of mass → must appear in > half the decoded symbols
    assert syms.count(0) * 2 > len(syms), (
        f"dominant (slots={dominant_slots}/{PV_AC_FREQ_TOTAL}): "
        f"appeared {syms.count(0)}/{len(syms)}"
    )


# ---------------------------------------------------------------------------
# 2. Two adjacent symbols hold virtually all mass
# ---------------------------------------------------------------------------

@given(
    n=st.integers(min_value=2, max_value=32),
    pair_i=st.integers(min_value=0, max_value=30),
    split=st.floats(
        min_value=0.02, max_value=0.98,
        allow_nan=False, allow_infinity=False,
    ),
    ct_seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
def test_two_symbol_concentration(n, pair_i, split, ct_seed):
    """
    Symbols pair_i and pair_i+1 share nearly all of PV_AC_FREQ_TOTAL; every
    other symbol holds the minimum of 1 slot.  `split` controls the fraction
    given to pair_i.  Tests that the coder handles heavily bimodal distributions
    across the full range of splits, including the nearly-equal (split≈0.5) and
    nearly-degenerate (split≈0.02 or split≈0.98) cases.
    """
    assume(pair_i + 1 < n)

    n_others    = n - 2
    pair_budget = PV_AC_FREQ_TOTAL - n_others
    assume(pair_budget >= 2)

    f0 = max(1, round(split * pair_budget))
    f1 = pair_budget - f0
    assume(f0 >= 1 and f1 >= 1)

    freqs             = [1] * n
    freqs[pair_i]     = f0
    freqs[pair_i + 1] = f1

    syms = cli_driver.stat_encode(_cumfreq(freqs), _ciphertext(ct_seed))
    _check(syms, n, "two_symbol")


# ---------------------------------------------------------------------------
# 3. Binary-boundary: cumfreq aligned to exact powers of 2
# ---------------------------------------------------------------------------
#
# Family A: two symbols split at 2^k for k = 1 … 25.
#   k=25 → boundary at 2^25 = PV_AC_FREQ_TOTAL/2 (exact E1/E2 threshold)
#   k=24 → boundary at 2^24 (exact E3 lower bound)
#   k=25 + k=24 combined → boundary at 3·2^24 (exact E3 upper bound)
#
# Family B: n symbols with freq[i] = 2^(26−i) for i = 0..n−2; last gets remainder.
#   Every internal cumfreq boundary is a sum of distinct powers of 2.

def _build_binary_boundary_cases() -> list[tuple[str, list[int]]]:
    cases: list[tuple[str, list[int]]] = []

    # Family A
    for k in range(1, 26):
        f0 = 1 << k
        f1 = PV_AC_FREQ_TOTAL - f0
        if f0 >= 1 and f1 >= 1:
            cases.append((f"2sym_2^{k}", [f0, f1]))

    # Family B: cascade of halving frequencies
    for n in range(2, 27):
        freqs = [1 << (26 - i) for i in range(n - 1)]
        last  = PV_AC_FREQ_TOTAL - sum(freqs)
        if last >= 1:
            cases.append((f"cascade_{n}sym", freqs + [last]))

    return cases


_BINARY_BOUNDARY_CASES = _build_binary_boundary_cases()


@pytest.mark.parametrize(
    "label,freqs",
    _BINARY_BOUNDARY_CASES,
    ids=[c[0] for c in _BINARY_BOUNDARY_CASES],
)
def test_binary_boundary(label: str, freqs: list[int]) -> None:
    """
    Verify that the AC coder produces valid symbols for distributions whose
    cumulative frequency boundaries land on exact powers of 2.  These stress-
    test the E1/E2/E3 renormalisation guards which compare against 2^25 and
    2^24 (the half- and quarter-range thresholds).
    """
    n    = len(freqs)
    syms = cli_driver.stat_encode(_cumfreq(freqs), _ciphertext(0))
    _check(syms, n, label)


# ---------------------------------------------------------------------------
# 4. Arbitrary: completely random valid distributions
# ---------------------------------------------------------------------------

@st.composite
def _arbitrary_cumfreq(draw: st.DrawFn) -> list[int]:
    """
    Build a random valid cumfreq by sampling n−1 unique sorted cut points
    in (0, PV_AC_FREQ_TOTAL), yielding n symbols each with frequency ≥ 1.
    """
    n    = draw(st.integers(min_value=2, max_value=16))
    cuts = sorted(draw(st.lists(
        st.integers(min_value=1, max_value=PV_AC_FREQ_TOTAL - 1),
        min_size=n - 1,
        max_size=n - 1,
        unique=True,
    )))
    boundaries = [0] + cuts + [PV_AC_FREQ_TOTAL]
    return boundaries   # already a valid cumfreq list


@given(
    cumfreq=_arbitrary_cumfreq(),
    ct_seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=80, suppress_health_check=[HealthCheck.too_slow])
def test_arbitrary_distribution(cumfreq: list[int], ct_seed: int) -> None:
    """
    Completely arbitrary valid cumfreq tables — no crashes and valid symbol
    indices for any distribution the AC coder might encounter.
    """
    n    = len(cumfreq) - 1
    syms = cli_driver.stat_encode(cumfreq, _ciphertext(ct_seed))
    _check(syms, n, "arbitrary")
