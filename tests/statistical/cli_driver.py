"""
cli_driver.py — thin wrapper around perniciosavulpis-cli subprocess calls.

Module must be initialised by calling init() before any other function is used.
conftest.py does this automatically as a session-scoped fixture.
"""

import subprocess

_CLI_PATH: str | None = None
_WORDLIST_PATH: str | None = None
_WORDLIST: list[str] | None = None   # index = token_id → word


def init(cli_path: str, wordlist_path: str) -> None:
    """Called once per pytest session by conftest.py."""
    global _CLI_PATH, _WORDLIST_PATH, _WORDLIST
    _CLI_PATH = cli_path
    _WORDLIST_PATH = wordlist_path
    with open(wordlist_path) as f:
        _WORDLIST = [line.rstrip("\n\r") for line in f if line.strip()]


def _require_init() -> None:
    if _CLI_PATH is None:
        raise RuntimeError("cli_driver.init() has not been called")


def _token_to_word(token_id: int) -> str:
    assert _WORDLIST is not None
    return _WORDLIST[token_id]


def _word_to_token(word: str) -> int:
    assert _WORDLIST is not None
    return _WORDLIST.index(word)


def encode(seed: int, prompt: bytes, ciphertext: bytes) -> list[int]:
    """
    Invoke the 'encode' subcommand.

    prompt    — each byte is a token id (0-255); converted to words via wordlist.
    ciphertext — raw bytes of the ciphertext to encode.
    Returns the resulting token sequence as a list of integer token IDs.
    """
    _require_init()
    hex_seed  = format(seed, "016x")
    hex_input = ciphertext.hex()
    cmd = [
        _CLI_PATH, "encode",
        "--wordlist", _WORDLIST_PATH,
        "--seed",     hex_seed,
        "--input",    hex_input,
    ]
    if prompt:
        prompt_words = " ".join(_token_to_word(b) for b in prompt)
        cmd += ["--prompt", prompt_words]

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    words = result.stdout.strip().split()
    return [_word_to_token(w) for w in words if w]


def decode(seed: int, prompt: bytes, tokens: list[int]) -> bytes:
    """
    Invoke the 'decode' subcommand.

    tokens — list of integer token IDs; converted to words via wordlist.
    Returns the recovered ciphertext as bytes.
    """
    _require_init()
    hex_seed    = format(seed, "016x")
    token_words = " ".join(_token_to_word(t) for t in tokens)
    cmd = [
        _CLI_PATH, "decode",
        "--wordlist", _WORDLIST_PATH,
        "--seed",     hex_seed,
        "--words",    token_words,
    ]
    if prompt:
        prompt_words = " ".join(_token_to_word(b) for b in prompt)
        cmd += ["--prompt", prompt_words]

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return bytes.fromhex(result.stdout.strip())


def roundtrip(seed: int, n_bits: int) -> dict:
    """
    Invoke the 'roundtrip' subcommand.

    Returns a dict with keys: 'bits in', 'bits out', 'tokens',
    'bits/token', '|K-K\'|', 'result'.
    """
    _require_init()
    cmd = [
        _CLI_PATH, "roundtrip",
        "--seed", format(seed, "016x"),
        "--bits", str(n_bits),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    out = {}
    for line in result.stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    # roundtrip returns 0 on OK, 1 on FAIL — normalise into the dict
    out["result"] = "OK" if result.returncode == 0 else "FAIL"
    return out


def stat_encode(cumfreq: list[int], ciphertext: bytes,
                max_symbols: int = 10_000) -> list[int]:
    """
    Invoke the 'stat-encode' test-hook subcommand.

    cumfreq     — cumulative frequency table as a list of uint32 values;
                  must start with 0 and end with PV_AC_FREQ_TOTAL (67108864).
    ciphertext  — raw bytes; sent as hex on stdin.
    max_symbols — stop after emitting this many symbols (default 10 000).
                  Prevents runaway memory use for near-degenerate distributions
                  where entropy per symbol approaches zero.
    Returns list of decoded symbol indices (one per symbol decoded).
    """
    _require_init()
    dist_str  = " ".join(str(v) for v in cumfreq)
    hex_input = ciphertext.hex()

    cmd = [_CLI_PATH, "stat-encode", "--distribution", dist_str]
    if max_symbols > 0:
        cmd += ["--max-symbols", str(max_symbols)]

    result = subprocess.run(
        cmd,
        input=hex_input,
        capture_output=True,
        text=True,
        check=True,
    )
    return [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]


def stat_encode_raw_probs(probs_str: str, ciphertext: bytes,
                          extra_args: list[str] | None = None,
                          max_symbols: int = 0) -> list[int]:
    """
    Invoke the 'stat-encode' test-hook with --probabilities mode.

    probs_str   — space-separated double probabilities string.
    ciphertext  — raw bytes; sent as hex on stdin.
    extra_args  — additional flags, e.g. ["--top-k", "64", "--top-p", "0.9"].
    max_symbols — stop after N symbols (0 = no limit).
    Returns list of decoded symbol indices.
    """
    _require_init()
    hex_input = ciphertext.hex()

    cmd = [_CLI_PATH, "stat-encode", "--probabilities", probs_str]
    if extra_args:
        cmd += extra_args
    if max_symbols > 0:
        cmd += ["--max-symbols", str(max_symbols)]

    result = subprocess.run(
        cmd,
        input=hex_input,
        capture_output=True,
        text=True,
        check=True,
    )
    return [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
