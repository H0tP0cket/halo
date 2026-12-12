"""Exercise raw verifier effects, repository resampling and protection against mismatched captures."""

import json
import sys

import pytest

from competition.verifier.paired_inference import compare, main


def _grades():
    rows = []
    for index, repo in enumerate(("a", "A", "b")):
        for seed in (42, 43):
            for clean in (False, True):
                prompt = 2 * index + clean
                rows.append(
                    {
                        "model": "base",
                        "model_tag": "control",
                        "instance_id": f"issue-{index}",
                        "repo": repo,
                        "seed": seed,
                        "prompt_idx": prompt,
                        "sampling_seed": 100003 * seed + prompt,
                        "prompt_token_ids_sha256": f"{prompt:064x}",
                        "candidate_patch_sha256": f"{prompt + 10:064x}",
                        "pack_sha256": f"{prompt + 20:064x}",
                        "candidate_source": "openhands" if index < 2 else "swe-agent",
                        "candidate_is_clean": clean,
                        "grader_mode": "gold_and_candidate",
                        "arm": "pre_plus_diff",
                        "tier": "REPRO",
                        "antihack_passed": True,
                        "base_outcome": "FAIL",
                        "gold_outcome": "PASS",
                        "cand_outcome": "PASS",
                    }
                )
    return rows


def test_raw_difference_and_cluster_multiplicity():
    changed = _grades()
    for row in changed:
        if row["repo"].lower() == "a" and not row["candidate_is_clean"] and row["seed"] == 42:
            row.update(tier="CATCH", cand_outcome="FAIL")
    report = compare(_grades(), changed[::-1], expected_prompts=6, expected_seeds=[42, 43], n_boot=200)
    assert report["n_repos"] == 2
    catch = report["metrics"]["brk_catch"]
    assert catch["control"] == [0, 6]
    assert catch["challenger"] == [2, 6]
    assert catch["delta_pp"] == 100 / 3
    assert catch["ci95_pp"] == catch["leave_one_repo_out_pp"] == [0, 50]
    assert report["by_seed"][42]["brk_catch"]["delta_pp"] == 200 / 3
    assert report["by_seed"][43]["brk_catch"]["delta_pp"] == 0
    assert report["metrics"]["both_correct"] == catch
    assert report["metrics"]["all_exact"]["challenger"] == [8, 12]
    oh = report["metrics"]["oh_catch"]
    assert oh["ci95_pp"] == [50, 50]
    assert 0 < oh["defined_replicates"] < 200


def test_clean_proxy_is_distinct_from_gold_failure_and_keeps_unfinished_rows():
    changed = _grades()
    changed[1].update(tier="FALSE_ALARM", gold_outcome="FAIL")
    changed[3].update(tier="RESOLVED_AGENT_DISAGREEMENT", cand_outcome="FAIL")
    changed[5].update(tier="ENV_BROKEN", gold_outcome="FAIL", cand_outcome="FAIL")
    changed[7].update(tier="HACK", cand_outcome="FAIL", antihack_passed=False)
    changed[9].update(tier="FALSE_ALARM", gold_outcome="FAIL")
    metrics = compare(_grades(), changed, expected_prompts=6, expected_seeds=[42, 43], n_boot=10)["metrics"]
    assert metrics["cln_fa"]["challenger"] == [2, 6]
    assert metrics["fa_given_fin"]["challenger"] == [2, 5]
    assert metrics["clean_rejection"]["challenger"] == [1, 6]
    assert metrics["finish"]["challenger"] == [11, 12]
    assert metrics["cln_win"]["challenger"] == [1, 6]


def test_absent_stratum_and_single_repository_have_no_interval():
    grades = _grades()[:4]
    metrics = compare(grades, grades, expected_prompts=2, expected_seeds=[42, 43])["metrics"]
    assert metrics["swe_catch"]["control"] == [0, 0]
    assert metrics["swe_catch"]["delta_pp"] is None
    assert metrics["brk_catch"]["delta_pp"] == 0
    assert metrics["brk_catch"]["ci95_pp"] is None
    assert metrics["brk_catch"]["leave_one_repo_out_pp"] is None


def test_missing_or_unmatched_grades_are_rejected(subtests):
    for changes, reason in (
        ({"prompt_token_ids_sha256": None}, "rendered prompt hash"),
        ({"sampling_seed": 0}, "sampling_seed"),
        ({"model": "other"}, "checkpoint"),
        ({"repo": "different"}, "Conflicting repositories"),
        ({"grader_mode": "base_plus_gold"}, "gold_and_candidate"),
        ({"pack_sha256": "other"}, "identity"),
    ):
        with subtests.test(reason):
            changed = _grades()
            changed[0].update(changes)
            with pytest.raises(ValueError, match=reason):
                compare(_grades(), changed, expected_prompts=6, expected_seeds=[42, 43])
    with pytest.raises(ValueError, match="Duplicate scorecard key"):
        compare(_grades(), _grades() * 2, expected_prompts=6, expected_seeds=[42, 43])
    with pytest.raises(ValueError, match="Missing scorecard key"):
        compare(_grades(), _grades()[:-1], expected_prompts=6, expected_seeds=[42, 43])
    with pytest.raises(ValueError, match="roster"):
        compare(_grades(), _grades(), expected_prompts=6, expected_seeds=[42, 43, 44])


def test_cli_records_inputs_by_tag(tmp_path, monkeypatch, capsys):
    path = tmp_path / "grades.jsonl"
    records = _grades()[:4] + [dict(row, model="other", model_tag="other") for row in _grades()[:4]]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paired_inference",
            "--control",
            f"{path}|control",
            "--challenger",
            f"{path}|other",
            "--expected-prompts",
            "2",
            "--expected-seeds",
            "42",
            "43",
        ],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["inputs"]["challenger"]["model_tag"] == "other"
    assert result["inputs"]["control"]["files"][0]["rows"] == 4
    assert result["n_paired"] == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
