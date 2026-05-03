"""
test_roundtrip_at_scale.py
Smoke-test the Meteor round-trip property at several input sizes,
including sizes far beyond what the C unit tests cover.

Property tested: |K - K'| < 64  for all sizes.

The 'roundtrip' CLI subcommand generates deterministic ciphertext
internally (seed 0x5EED5EED5EED5EED, distinct from the model seed),
encodes it, decodes it, and reports K, K', and tokens.

MODEL_SEED = 0xDEADBEEFCAFEBABE  (fixed for reproducibility)
"""

import pytest
import cli_driver

MODEL_SEED = 0xDEADBEEFCAFEBABE

# Sizes: small edge case, moderate, large, very large (1 Mbit)
SIZES = [64, 1024, 65536, 1048576]


@pytest.mark.parametrize("n_bits", SIZES)
def test_roundtrip_at_scale(n_bits):
    result = cli_driver.roundtrip(seed=MODEL_SEED, n_bits=n_bits)

    bits_in  = int(result["bits in"])
    bits_out = int(result["bits out"])
    tokens   = int(result["tokens"])
    bpt      = float(result["bits/token"])

    diff = abs(bits_in - bits_out)

    print(f"\n  n_bits={n_bits}: K={bits_in}, K'={bits_out}, "
          f"|K-K'|={diff}, tokens={tokens}, bits/token={bpt:.3f}")

    assert result["result"] == "OK", (
        f"roundtrip returned FAIL for n_bits={n_bits}"
    )
    assert diff < 64, (
        f"n_bits={n_bits}: |K-K'|={diff} >= 64"
    )
    if n_bits >= 64:
        assert tokens > 0, f"n_bits={n_bits}: expected at least one token"
    if n_bits >= 256:
        assert 6.0 < bpt < 10.0, (
            f"n_bits={n_bits}: bits/token={bpt:.3f} outside expected range (6, 10) "
            "for vocab_size=256 mock model"
        )
