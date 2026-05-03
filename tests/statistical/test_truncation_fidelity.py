"""
test_truncation_fidelity.py
Statistical validation that the C pv_distribution_truncate_and_quantize
implementation produces the same cumulative frequency table as a reference
Python implementation of the same algorithm.

METHOD
------
For each test case:
  1. Generate a raw probability distribution in Python.
  2. Apply the same truncation algorithm in Python (temperature, top-k, top-p,
     threshold cutoff, quantization, overfill trim, remainder add).
  3. Pass the raw probabilities + truncation params to the CLI via
       stat-encode --probabilities "p0 p1 ... pN" --top-k K --top-p P
     with uniformly random hex ciphertext on stdin.
  4. Collect the resulting symbol histogram.
  5. Build the expected distribution from the Python-computed cumfreq.
  6. Chi-squared goodness-of-fit: assert p > 0.001.

This verifies that the C and Python implementations produce the same cumfreq
table for non-trivial truncation parameters.

Seeds:
  CIPHERTEXT_SEED = 0xC0FFEE42C0FFEE42
  HONEST_SEED     = 0xF00DF00DF00DF00D
"""

import math
import numpy as np
import pytest
from scipy import stats
import cli_driver

PV_AC_FREQ_TOTAL = 1 << 26   # must match PV_AC_PRECISION in arithmetic_coder.h
CIPHERTEXT_SEED  = 0xC0FFEE42C0FFEE42
N_SYMBOLS_TARGET = 50_000    # aim for this many decoded symbols


# ---------------------------------------------------------------------------
# Python reference implementation of pv_distribution_truncate_and_quantize
# ---------------------------------------------------------------------------

def py_truncate_and_quantize(tokens, probs, top_k=0, top_p=1.0, temperature=1.0,
                              total=PV_AC_FREQ_TOTAL):
    """
    Python reference matching the C algorithm step-by-step.

    Returns (cumfreq_list, out_tokens_list) where:
      cumfreq_list[0] == 0, cumfreq_list[-1] == total
      out_tokens_list has len(cumfreq_list) - 1 entries

    Steps mirror distribution.c exactly.
    """
    probs = np.array(probs, dtype=np.float64)
    tokens = list(tokens)
    n = len(probs)
    assert n > 0

    # Step 1: clamp to [1e-30, inf), renormalize
    probs = np.maximum(probs, 1e-30)
    probs = probs / probs.sum()

    # Step 2: apply temperature (skip if T == 1.0)
    if temperature != 1.0:
        probs = np.exp(np.log(probs) / temperature)
        probs = probs / probs.sum()

    # Step 3: sort by probability descending, token_id ascending for ties
    # Build (prob, token_id) pairs and sort with stable total order
    order = sorted(range(n), key=lambda i: (-probs[i], tokens[i]))
    probs  = probs[order]
    tokens = [tokens[i] for i in order]

    # Step 4: automatic threshold cutoff
    threshold = 1.0 / total
    k = n
    for i in range(n):
        if probs[i] < threshold:
            k = i
            break
    min_k = min(2, n)
    if k < min_k:
        k = min_k

    # Step 5: top-k cutoff
    if top_k > 0 and k > top_k:
        k = top_k

    # Step 6: top-p nucleus cutoff
    if top_p < 1.0 and k > 0:
        cum = 0.0
        new_k = k
        for i in range(k):
            cum += probs[i]
            if cum >= top_p:
                new_k = i + 1
                break
        if new_k == 0:
            new_k = 1
        k = new_k
    if k == 0:
        k = 1

    # Step 7: renormalize surviving k probabilities
    surviving = probs[:k]
    tokens_k  = tokens[:k]
    s = surviving.sum()
    surviving = surviving / s

    # Step 8: scale by total and round
    freqs = np.round(surviving * total).astype(np.int64)
    freqs = np.maximum(freqs, 1)  # enforce minimum 1

    # Step 9: build cumsum, trim overfill
    k_out = k
    cum = 0
    for i in range(k):
        cum += freqs[i]
        if cum > total:
            k_out = i
            break
    if k_out == 0:
        k_out = 1

    freqs    = freqs[:k_out]
    tokens_k = tokens_k[:k_out]

    # Step 10: add remainder to freq[0]
    actual_sum = int(freqs.sum())
    remainder  = total - actual_sum
    freqs[0]  += remainder

    assert int(freqs.sum()) == total, f"freq sum {freqs.sum()} != {total}"
    assert freqs[0] > 0

    # Step 11: build cumfreq
    cumfreq = np.zeros(k_out + 1, dtype=np.int64)
    cumfreq[1:] = np.cumsum(freqs)
    assert int(cumfreq[-1]) == total

    return cumfreq.tolist(), tokens_k


def merge_sparse_bins(obs, exp, min_exp=5.0):
    """Merge tail bins until every expected count >= min_exp."""
    obs = list(obs)
    exp = list(exp)
    while len(obs) > 1 and exp[-1] < min_exp:
        obs[-2] += obs[-1]; obs.pop()
        exp[-2] += exp[-1]; exp.pop()
    return np.array(obs, dtype=float), np.array(exp, dtype=float)


# ---------------------------------------------------------------------------
# Test cases: (name, raw_probs, truncation_params)
# truncation_params = dict with keys top_k, top_p, temperature
# ---------------------------------------------------------------------------

def _geometric_probs(n=1000, r=0.85):
    """Geometric probability mass with heavy tail; not yet normalized."""
    k = np.arange(n, dtype=np.float64)
    p = (1.0 - r) * (r ** k)
    p /= p.sum()
    return p


def _uniform_probs(n=500):
    return np.ones(n) / n


def _skewed_probs(n=200, heavy=5, heavy_mass=0.90):
    """First `heavy` tokens share heavy_mass, rest share the remainder."""
    p = np.full(n, (1.0 - heavy_mass) / (n - heavy))
    p[:heavy] = heavy_mass / heavy
    return p


TEST_CASES = [
    # (name, probs_array, top_k, top_p, temperature)
    ("geometric_topk64",
     _geometric_probs(1000, 0.85),
     64, 1.0, 1.0),

    ("geometric_topp090",
     _geometric_probs(500, 0.80),
     0, 0.90, 1.0),

    ("uniform_topk32",
     _uniform_probs(256),
     32, 1.0, 1.0),

    ("skewed_topp095",
     _skewed_probs(200, 5, 0.92),
     0, 0.95, 1.0),

    ("geometric_temperature_0_5",
     _geometric_probs(256, 0.80),
     0, 1.0, 0.5),

    ("geometric_temperature_2_0",
     _geometric_probs(256, 0.80),
     0, 1.0, 2.0),
]


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,probs,top_k,top_p,temperature",
                         TEST_CASES, ids=[tc[0] for tc in TEST_CASES])
def test_truncation_fidelity(name, probs, top_k, top_p, temperature):
    n_raw = len(probs)
    tokens_in = list(range(n_raw))

    # --- Python reference quantization ---
    cumfreq_py, out_tokens = py_truncate_and_quantize(
        tokens_in, probs,
        top_k=top_k, top_p=top_p, temperature=temperature
    )
    n_out = len(cumfreq_py) - 1
    assert cumfreq_py[0] == 0
    assert cumfreq_py[-1] == PV_AC_FREQ_TOTAL
    assert n_out >= 1

    # Quantized probabilities for expected counts
    freqs_py = np.diff(cumfreq_py).astype(np.float64)
    q_probs  = freqs_py / PV_AC_FREQ_TOTAL

    # --- Generate ciphertext large enough for N_SYMBOLS_TARGET symbols ---
    bits_per_sym = max(1.0, -math.log2(float(q_probs.max()) + 1e-12))
    n_ct_bytes   = int(N_SYMBOLS_TARGET * bits_per_sym / 8.0 * 1.25) + 64
    rng          = np.random.default_rng(seed=CIPHERTEXT_SEED)
    ciphertext   = rng.integers(0, 256, size=n_ct_bytes, dtype=np.uint8).tobytes()

    # --- Build the probabilities string for the CLI ---
    probs_str = " ".join(f"{p:.17g}" for p in probs)

    # --- Build extra kwargs for the CLI call ---
    extra_args = []
    if top_k > 0:
        extra_args += ["--top-k", str(top_k)]
    if top_p < 1.0:
        extra_args += ["--top-p", str(top_p)]
    if temperature != 1.0:
        extra_args += ["--temperature", str(temperature)]

    # --- Call the CLI stat-encode with --probabilities ---
    symbols = cli_driver.stat_encode_raw_probs(probs_str, ciphertext,
                                               extra_args=extra_args)
    n_ac = len(symbols)
    assert n_ac >= 100, f"{name}: too few symbols decoded ({n_ac})"

    # --- AC histogram over n_out bins ---
    # symbols are indices 0..n_out-1 (into the truncated distribution)
    ac_hist, _ = np.histogram(symbols, bins=np.arange(n_out + 1) - 0.5)

    # --- Expected counts ---
    exp_counts = n_ac * q_probs

    # --- Merge sparse bins ---
    ac_obs, exp_merged = merge_sparse_bins(ac_hist, exp_counts)

    chi2, p_value = stats.chisquare(ac_obs, f_exp=exp_merged)

    # --- Diagnostics ---
    print(f"\n{name}:")
    print(f"  n_raw={n_raw}, n_out={n_out}, n_ct_bytes={n_ct_bytes}, n_ac={n_ac}")
    print(f"  top_k={top_k}, top_p={top_p}, temperature={temperature}")
    print(f"  chi2={chi2:.2f}, p={p_value:.4f}, n_bins={len(ac_obs)}")

    rel_dev = np.abs(ac_obs - exp_merged) / np.maximum(exp_merged, 1)
    top3 = np.argsort(-rel_dev)[:3]
    for i in top3:
        print(f"  bin[{i}]: obs={ac_obs[i]:.0f}  exp={exp_merged[i]:.1f}"
              f"  |dev|={rel_dev[i]:.3f}")

    assert p_value > 0.001, (
        f"{name}: chi-squared FAILED\n"
        f"  p={p_value:.6f} <= 0.001\n"
        f"  chi2={chi2:.2f}, n_bins={len(ac_obs)}, n_ac={n_ac}"
    )
