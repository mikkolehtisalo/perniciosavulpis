# Statistical validation tests

This directory contains statistical validation tests written in Python.
They drive the `perniciosavulpis-cli` binary and analyse its output using
`scipy` and `numpy`.

These tests are **not part of CTest** because they:
- require Python ≥ 3.10, numpy ≥ 1.24, scipy ≥ 1.11, and pytest ≥ 7.0
- produce probabilistic results that must be interpreted statistically

CTest (run via `ctest`) covers fast, deterministic properties (round-trip
identity, bit-exact scaling, range narrowing math).  These tests cover
statistical properties that are hard to express in C and easy in Python.

## Running

```sh
# From repo root — builds first, then runs all statistical tests:
make stat-test

# Or manually:
cmake --build build -j
cd tests/statistical
pip install -r requirements.txt
python -m pytest -v -s
```

## Test files

| File | What it tests |
|------|--------------|
| `test_distribution_fidelity.py` | AC decoder symbol distribution matches the given probability table (chi-squared, p > 0.001) for three distribution shapes |
| `test_roundtrip_at_scale.py` | `\|K − K'\| < 64` holds at 64 b, 1024 b, 65536 b, 1048576 b |

## `stat-encode` CLI test hook

`test_distribution_fidelity.py` uses the `stat-encode` subcommand of the
CLI.  This is a test hook that operates **below** the Meteor abstraction:
it runs the AC decoder directly with a caller-supplied fixed cumfreq table,
bypassing the language model entirely.

```
# Usage:
echo <hex-bytes> | perniciosavulpis-cli stat-encode \
    --distribution "0 <uint32...> 67108864"
# stdout: one symbol index per line
# stderr: "<N> symbols from <K> bits"
```

The distribution values must be uint32 cumulative frequencies summing to
`PV_AC_FREQ_TOTAL = 67108864 = 2^26` (see `arithmetic_coder.h`).

## Dependencies

```
scipy>=1.11
numpy>=1.24
pytest>=7.0
```

Install via: `pip install -r tests/statistical/requirements.txt`
