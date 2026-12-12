# Preparing verifier training inputs

Use a fresh output directory and a unique run tag. Keep prior prompts, raw engine captures, grades, replay results, summaries, and split assignments together. The commands below run from this directory and assume the shell variables point to local artifacts.

1. Freeze the split before choosing samples. Use the complete candidate population, one protected repository per line (including Dev, Val, Test and other reserved sets), and one unsplit historical dataset per ancestor that used the legacy split. Supply the actual seed and fraction for those ancestors. The defaults are 42 and 0.05. Reuse the saved file for descendants. Check lineage and near-duplicates separately. A checksum cannot detect omitted ancestors.

   ```sh
   python build_fixed_split.py --population "$CORE" --population "$ADDITIONS" \
     --ancestor "$FIRST_FIT" --ancestor "$SECOND_FIT" --protected "$PROTECTED" --output "$SPLIT"
   ```

2. Exclude protected issues before collecting new data. Keep both internal partitions in the unsplit artifact. Use the new P0 output directories ending in `_unverified`, referring to the candidate patch instruction. Grade with leak checks enabled and regrade CATCH and REPRO with the same task table. Retain raw completions separately. A confirmed clean failure vetoes a test. Missing clean evidence or unresolved replay errors exclude it. New replays also check for clean patches identical to the maintainer patch after test removal. Older replays cannot prove all of these properties.

3. Use the appropriate L4 or C series dataset builder with the new files. The default protected Test list comes from the locked split metadata. Keep the verified L4-5 summary beside its JSONL when building C2. Check retained groups by split, source, and side, including how many have distinct winners and losers. An internal split surviving with just one group is insufficient for judging progress.

4. For offline GRPO, join verified groups to the raw rollout files. Repeat the rollouts flag for additional shards. The join checks sample order and the capture digest. Historical text alone cannot establish token identity.

   ```sh
   python sampled_groups.py --groups "$GROUPS" --rollouts "$RAW" --output "$SAMPLED"
   ```

5. For a future HF job, supply `--split-manifest "$SPLIT"` to `hf_train_halo.py`. Use `--dataset-jsonl "$SAMPLED"` for GRPO. The worker overlays the two sampled-token reader files on a private copy of the image package. Use the original sampling tokenizer, matching sequence limits and the same template. For self-distillation, supply the verified demonstration JSONL and its `--admission-summary`. Validate on a small batch on the target image before a full run. These changes cover the HF launcher. Other launchers need separate validation.

For historical reproduction with archived inputs, the four builders accept `--legacy-admission` and the HF launcher accepts `--legacy-reproduction` for the original per-stage split and text path. These options cannot reconstruct old raw token IDs. Reproduce old generation with the original revision and settings. Keep evaluation independent of training filters.
