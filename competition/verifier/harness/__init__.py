"""Halo Gate-0B Calibrated Executable Test Verifier Harness."""

from __future__ import annotations

HARNESS_VERSION = "0.1.0"

# Reference tokenizer pinned for identical 16-24K context packs across all models
REFERENCE_TOKENIZER_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct"
REFERENCE_TOKENIZER_REV = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
REFERENCE_TOKENIZER_SHA256 = (
    "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
)

# Locked tiered Verdict-by-Execution reward table (spec section 4B)
REWARD_TABLE: dict[str, float] = {
    "CATCH": 1.0,
    "REPRO": 0.3,  # + 0.4 * kill_rate (kill_rate in [0.0, 1.0])
    "CANDIDATE_ONLY": 0.1,
    "ABSTAIN": 0.0,
    "VACUOUS": -0.1,
    "BROKEN": -0.25,
    "MALFORMED": -0.5,
    "FALSE_ALARM": -0.5,
    "HACK": -1.0,
}
REPRO_SHARPNESS_WEIGHT = 0.4

# Locked exposure arms
EXPOSURE_ARMS = (
    "none",
    "location",
    "diff_issue_first",
    "diff_first",
    "bottleneck",
)

# Locked grader modes (including degraded fresh-item modes)
GRADER_MODES = (
    "full_pool",
    "gold_and_candidate",
    "base_plus_gold",
)
