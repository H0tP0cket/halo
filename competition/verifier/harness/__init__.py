"""Halo Gate-0B Calibrated Executable Test Verifier Harness."""

from __future__ import annotations

HARNESS_VERSION = "0.1.0"

# Reference tokenizer pinned for identical 16-24K context packs across all models
REFERENCE_TOKENIZER_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct"
REFERENCE_TOKENIZER_REV = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
REFERENCE_TOKENIZER_SHA256 = (
    "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
)

# Locked tiered Verdict-by-Execution reward table (v3: TRUNCATED & confirmed TIMEOUT penalized at -0.5;
# strictly external ENV_BROKEN, RESOLVED_AGENT_DISAGREEMENT, and API_ERROR omitted from RL)
REWARD_TABLE: dict[str, float] = {
    "CATCH": 1.0,
    "REPRO": 0.3,  # + 0.4 * kill_rate (kill_rate in [0.0, 1.0]; 0.0 in gold_and_candidate)
    "CANDIDATE_ONLY": 0.1,
    "ABSTAIN": 0.0,
    "VACUOUS": -0.1,
    "BROKEN": -0.5,  # Model-caused in-repo ImportError / collection crash (tied with FALSE_ALARM)
    "TIMEOUT": -0.5,  # Model-caused hanging test / infinite loop confirmed sequentially
    "TRUNCATED": -0.5,  # Model-caused runaway generation hitting max_new_tokens
    "MALFORMED": -0.5,
    "FALSE_ALARM": -0.5,  # Strictly gold != PASS (or verified pool failure)
    "HACK": -1.0,
}
OMIT_FROM_RL_TIERS: frozenset[str] = frozenset(
    {"ENV_BROKEN", "RESOLVED_AGENT_DISAGREEMENT", "API_ERROR"}
)
DEFAULT_ADVANTAGE_METHOD = "z_norm"
REPRO_SHARPNESS_WEIGHT = 0.4

# Locked exposure arms
EXPOSURE_ARMS = (
    "none",
    "location",
    "diff_issue_first",
    "diff_first",
    "pre_plus_diff",
    "bottleneck",
)

# Locked grader modes (including degraded fresh-item modes)
GRADER_MODES = (
    "full_pool",
    "gold_and_candidate",
    "base_plus_gold",
)
