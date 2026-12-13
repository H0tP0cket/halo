"""$0-HF Colab G4 (96 GB Blackwell) Bit-Exact Chunked FlexAttention Halo Trainer (SDPG & Offline GRPO).

Implements Halo's exact mathematical objectives from `halo/trainers/distillation/self_distillation.py`
and `halo/trainers/grpo/objective/offline_loss.py` using `attn_implementation="flex_attention"` +
chunked 512-token completion-only `lm_head` backward (peak VRAM ~52 GB on 96 GB G4 even at 28K ctx!).

Features:
  - Mode `sdpg`: Exact Halo Self-Distillation (SFT CE + `sdpg_beta_base * reverse_kl(p_s || SG[q_t])`
    + `reference_kl_coef * k3_kl(p_s || SG[p_ref])`), supervising full `analysis + final + <|return|>`,
    saving quarter checkpoints (`checkpoint-6, 12, 24, final`) to HF bucket `/adapters/<run_tag>/`.
  - Mode `grpo`: Exact Halo Offline GRPO (`prob_weighted`, `min_log_prob=-3.0`, `kl_beta=0.04`,
    `KL_LOGRATIO_CLAMP=5.0`, `z_norm`, `loss_type=grpo`, exact `sampled_token_ids`, `grad_accum=8`
    completion rows with exact `sum(1/group_size)` step normalizer), supporting `--init-adapter`!
  - Optional post-train in-session `Val150` Seed 42 screening (`V5_POST_EVAL_TAGS`) reusing the
    already-cached BF16 weights on disk for zero extra download overhead!
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


HINT_TEMPLATE = (
    "\n[Behavioral Hint] Focus your test on this issue behavior: {answer}. "
    "Derive your test strictly from the issue and code without mentioning this hint.\n"
)


def _ensure_deps() -> None:
    need = []
    for mod, pkg in [
        ("peft", "peft"),
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("vllm", "vllm"),
    ]:
        try:
            __import__(mod)
        except Exception:
            need.append(pkg)
    if need:
        print(f"[G4 TRAIN] Installing {need}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)


def _upload_dir(api, bucket_id: str, local_dir: Path, remote_prefix: str) -> None:
    adds = []
    for f in local_dir.rglob("*"):
        if f.is_file():
            rel = f.relative_to(local_dir).as_posix()
            adds.append((str(f), f"{remote_prefix.rstrip('/')}/{rel}"))
    api.batch_bucket_files(bucket_id=bucket_id, add=adds)
    mb = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file()) / 1e6
    print(f"[BUCKET UP] Uploaded {len(adds)} files ({mb:.1f} MB) -> {remote_prefix}", flush=True)


def _download_bucket_dir(api, bucket_id: str, remote_dir: str, local_dir: Path) -> None:
    prefix = remote_dir.rstrip("/") + "/"
    files = []
    for e in api.list_bucket_tree(bucket_id, prefix=prefix, recursive=True):
        if getattr(e, "type", "") == "file":
            dst = local_dir / e.path[len(prefix) :]
            dst.parent.mkdir(parents=True, exist_ok=True)
            files.append((e.path, str(dst)))
    api.download_bucket_files(bucket_id=bucket_id, files=files)


def _download_adapter_chain(api, bucket_id: str, vol_path: str) -> str:
    if not vol_path or not vol_path.startswith("/vol/"):
        return vol_path
    local_dir = Path(vol_path)
    if not (local_dir / "adapter_config.json").is_file():
        _download_bucket_dir(api, bucket_id, vol_path[len("/vol/") :].strip("/"), local_dir)
    cf = local_dir / "parent_adapter_chain.json"
    if cf.is_file():
        for anc in json.loads(cf.read_text(encoding="utf-8")):
            if isinstance(anc, str) and anc.startswith("/vol/"):
                _download_adapter_chain(api, bucket_id, anc)
    return str(local_dir)


def _apply_split_manifest(rows: list[dict], manifest: dict, seed: int) -> tuple[list[dict], list[dict]]:
    tr_repos = {r.lower() for r in manifest["train_repos"]}
    ev_repos = {r.lower() for r in manifest["eval_repos"]}
    tr = [r for r in rows if str(r.get("repo", "")).lower() in tr_repos]
    ev = [r for r in rows if str(r.get("repo", "")).lower() in ev_repos]
    rng = random.Random(seed)
    rng.shuffle(tr)
    return tr, ev


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def _encode_sdpg_pair(tok, row: dict, max_length: int) -> tuple[list[int], int, list[int], int] | None:
    """Return `(student_ids, student_resp_start, teacher_ids, teacher_resp_start)` with bit-exact aligned response."""
    msgs = row["messages"]
    assert msgs[-1]["role"] == "assistant"
    prompt_msgs = msgs[:-1]

    # Render full student conversation & student prompt prefix (up to FIRST `<|start|>assistant` of final turn, i.e. before `<|channel|>analysis`!)
    s_full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    s_pref_txt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    if not s_full_txt.startswith(s_pref_txt):
        # Fallback: locate `<|start|>assistant<|channel|>analysis` directly
        marker = "<|start|>assistant<|channel|>analysis"
        idx = s_full_txt.rfind(marker)
        if idx < 0:
            return None
        s_pref_txt = s_full_txt[: idx + len("<|start|>assistant")]
    s_resp_txt = s_full_txt[len(s_pref_txt) :]
    s_pref_ids = tok.encode(s_pref_txt, add_special_tokens=False)
    s_resp_ids = tok.encode(s_resp_txt, add_special_tokens=False)
    s_ids = s_pref_ids + s_resp_ids
    if len(s_resp_ids) < 10 or len(s_ids) > max_length:
        return None

    # Build teacher messages with privileged hint appended to last user message
    hint = str(row.get("hint") or "").strip()
    t_ids = s_ids
    t_pref_len = len(s_pref_ids)
    if hint:
        t_msgs = json.loads(json.dumps(msgs))
        for m in reversed(t_msgs[:-1]):
            if m.get("role") == "user":
                m["content"] = str(m.get("content") or "") + HINT_TEMPLATE.format(answer=hint)
                break
        t_full_txt = tok.apply_chat_template(t_msgs, tokenize=False, add_generation_prompt=False)
        t_pref_txt = tok.apply_chat_template(t_msgs[:-1], tokenize=False, add_generation_prompt=True)
        if not t_full_txt.startswith(t_pref_txt):
            marker = "<|start|>assistant<|channel|>analysis"
            t_idx = t_full_txt.rfind(marker)
            if t_idx < 0:
                return None
            t_pref_txt = t_full_txt[: t_idx + len("<|start|>assistant")]
        t_pref_ids = tok.encode(t_pref_txt, add_special_tokens=False)
        t_resp_ids = tok.encode(t_full_txt[len(t_pref_txt) :], add_special_tokens=False)
        if t_resp_ids != s_resp_ids:
            t_resp_ids = list(s_resp_ids)
        t_ids = t_pref_ids + t_resp_ids
        t_pref_len = len(t_pref_ids)
        if len(t_ids) > max_length:
            return None

    return s_ids, len(s_pref_ids), t_ids, t_pref_len


def _save_adapter(model, tok, out_dir: Path, parent_chain: list[str], meta: dict) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    if parent_chain:
        (out_dir / "parent_adapter_chain.json").write_text(json.dumps(parent_chain, indent=2) + "\n", encoding="utf-8")
    (out_dir / "g4_train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def train_sdpg(
    model, tok, train_rows: list[dict], eval_rows: list[dict], cfg: dict, out_root: Path, parent_chain: list[str]
) -> dict:
    import torch
    import torch.nn.functional as F

    max_len = int(cfg["max_length"])
    beta_sdpg = float(cfg["sdpg_beta_base"])
    ref_kl_coef = float(cfg["reference_kl_coef"])
    lr = float(cfg["lr"])
    grad_accum = int(cfg["grad_accum"])
    warmup_steps = int(cfg["warmup_steps"])
    chunk_sz = 512

    tr_enc = [e for r in train_rows if (e := _encode_sdpg_pair(tok, r, max_len)) is not None]
    ev_enc = [e for r in eval_rows if (e := _encode_sdpg_pair(tok, r, max_len)) is not None]
    assert tr_enc, "No SDPG rows survived encoding!"

    # Verify full-trace analysis+final+<|return|> mask on row 0
    s0, sp0, t0, tp0 = tr_enc[0]
    sup0 = s0[sp0:]
    head0 = tok.decode(sup0[:16], skip_special_tokens=False)
    tail0 = tok.decode(sup0[-10:], skip_special_tokens=False)
    print(
        f"[G4 SDPG PREFLIGHT] train={len(tr_enc)}/{len(train_rows)} eval={len(ev_enc)}/{len(eval_rows)} | "
        f"beta={beta_sdpg} ref_kl={ref_kl_coef} | row0 s_len={len(s0)} t_len={len(t0)} sup={len(sup0)} | "
        f"head={head0!r} | tail={tail0!r}",
        flush=True,
    )
    assert "<|channel|>analysis<|message|>" in head0, f"Expected full-trace analysis supervision, got head={head0!r}"

    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.01, betas=(0.9, 0.999),
    )

    total_steps = max(1, len(tr_enc) // grad_accum)
    save_steps = sorted({max(1, round(total_steps * f)) for f in (0.25, 0.50, 0.92)})
    print(f"[G4 SDPG] total_steps={total_steps} grad_accum={grad_accum} save_steps={save_steps}", flush=True)

    saved_labels: list[str] = []
    step_logs = []
    global_step = 0
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    opt.zero_grad(set_to_none=True)
    acc_sft = acc_opd = acc_ref = 0.0
    acc_n = 0

    for idx, (s_ids, s_pref, t_ids, t_pref) in enumerate(tr_enc):
        # Drop trailing incomplete microbatch to match dataloader_drop_last=True parity
        if (idx // grad_accum) >= total_steps:
            break

        s_inp = torch.tensor([s_ids], dtype=torch.long, device="cuda:0")
        t_inp = torch.tensor([t_ids], dtype=torch.long, device="cuda:0")
        n_sup = len(s_ids) - s_pref
        # Position i predicts token i+1: supervised positions are [s_pref-1 .. len(s_ids)-2]
        hard_labels = s_inp[0, s_pref:]  # [n_sup]

        # 1. Privileged teacher hidden states (current adapter enabled, eval() + no_grad)
        h_teach = None
        if beta_sdpg > 0.0:
            model.eval()
            with torch.no_grad():
                th = backbone(input_ids=t_inp, use_cache=False).last_hidden_state
                h_teach = th[0, t_pref - 1 : len(t_ids) - 1, :].detach()
                del th
            model.train()

        # 2. Frozen reference hidden states (disable_adapter() + no_grad)
        h_ref = None
        if ref_kl_coef > 0.0:
            model.eval()
            with torch.no_grad(), model.disable_adapter():
                rh = backbone(input_ids=s_inp, use_cache=False).last_hidden_state
                h_ref = rh[0, s_pref - 1 : len(s_ids) - 1, :].detach()
                del rh
            model.train()

        # 3. Student forward (keeps autograd graph through backbone!)
        sh = backbone(input_ids=s_inp, use_cache=False).last_hidden_state
        h_stud = sh[0, s_pref - 1 : len(s_ids) - 1, :]  # [n_sup, D]

        # 4. Chunked zero-OOM exact loss + backward onto leaf copy h_leaf!
        h_leaf = h_stud.detach().requires_grad_(True)
        row_sft = row_opd = row_ref = 0.0
        for a in range(0, n_sup, chunk_sz):
            b = min(n_sup, a + chunk_sz)
            w_scale = (b - a) / float(n_sup * grad_accum)
            ls = lm_head(h_leaf[a:b]).float()
            ce = F.cross_entropy(ls, hard_labels[a:b], reduction="mean")
            loss_c = ce
            row_sft += float(ce.item()) * (b - a) / n_sup

            log_ps = F.log_softmax(ls, dim=-1) if (beta_sdpg > 0.0 or ref_kl_coef > 0.0) else None
            if beta_sdpg > 0.0 and h_teach is not None:
                with torch.no_grad():
                    lt = lm_head(h_teach[a:b]).float()
                    log_qt = F.log_softmax(lt, dim=-1)
                ps = log_ps.exp()
                rev_kl = (ps * (log_ps - log_qt)).sum(dim=-1).mean()
                loss_c = loss_c + beta_sdpg * rev_kl
                row_opd += float(rev_kl.item()) * (b - a) / n_sup
                del lt, log_qt, ps
            if ref_kl_coef > 0.0 and h_ref is not None:
                with torch.no_grad():
                    lr_t = lm_head(h_ref[a:b]).float()
                    log_pr = F.log_softmax(lr_t, dim=-1)
                ps = log_ps.exp()
                k3 = (ps * (log_ps - log_pr) + (log_pr.exp() - ps)).sum(dim=-1).mean()
                loss_c = loss_c + ref_kl_coef * k3
                row_ref += float(k3.item()) * (b - a) / n_sup
                del lr_t, log_pr, ps

            (loss_c * w_scale).backward()
            del ls, log_ps, loss_c

        h_stud.backward(h_leaf.grad)
        del sh, h_stud, h_leaf, h_teach, h_ref, s_inp, t_inp

        acc_sft += row_sft
        acc_opd += row_opd
        acc_ref += row_ref
        acc_n += 1

        if acc_n == grad_accum:
            cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            rec = {
                "step": global_step,
                "lr": round(cur_lr, 8),
                "sft": round(acc_sft / acc_n, 4),
                "opd": round(acc_opd / acc_n, 4),
                "ref_kl": round(acc_ref / acc_n, 4),
                "grad_norm": round(gn, 3),
                "elapsed_s": round(time.time() - t_tr0, 1),
            }
            step_logs.append(rec)
            print(f"[SDPG step {global_step:02d}/{total_steps}] {rec}", flush=True)
            acc_sft = acc_opd = acc_ref = 0.0
            acc_n = 0

            if global_step in save_steps:
                lbl = f"checkpoint-{global_step}"
                _save_adapter(model, tok, out_root / lbl, parent_chain, {"step": global_step, **cfg})
                saved_labels.append(lbl)

    _save_adapter(model, tok, out_root / "final", parent_chain, {"step": global_step, **cfg})
    saved_labels.append("final")
    return {
        "mode": "sdpg",
        "train_rows": len(tr_enc),
        "eval_rows": len(ev_enc),
        "steps": global_step,
        "saved_labels": saved_labels,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "train_sec": round(time.time() - t_tr0, 1),
        "step_logs": step_logs,
    }


def _find_subseq(seq: list[int], sub: list[int]) -> int:
    if not sub or len(sub) > len(seq):
        return -1
    last = -1
    m = len(sub)
    for i in range(len(seq) - m + 1):
        if seq[i : i + m] == sub:
            last = i
    return last


def train_grpo(
    model, tok, train_groups: list[dict], eval_groups: list[dict], cfg: dict, out_root: Path, parent_chain: list[str]
) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F

    lr = float(cfg["lr"])
    kl_beta = float(cfg["kl_beta"])
    min_log_prob = float(cfg["min_log_prob"])
    grad_accum = int(cfg["grad_accum"])
    warmup_steps = int(cfg["warmup_steps"])
    group_paired = bool(cfg.get("group_paired", True))
    final_weight = float(cfg.get("final_weight", 1.0))
    final_scope = str(cfg.get("final_weight_scope", "contrast"))  # "contrast" or "all"
    kl_clamp = 5.0
    chunk_sz = 512

    final_marker_ids = tok.encode("<|channel|>final<|message|>", add_special_tokens=False)

    # Expand groups into group-level lists so siblings stay together in the SAME optimizer update!
    grouped_rows: list[list[tuple[list[int], list[int], float, int, bool]]] = []
    n_flat = 0
    for g in train_groups:
        rews = np.asarray(g["rewards"], dtype=np.float64)
        std = float(np.std(rews))
        if std < 1e-8:
            continue
        advs = np.clip((rews - float(np.mean(rews))) / std, -10.0, 10.0).tolist()
        pids = g["prompt"]["sampled_token_ids"]
        gsz = len(advs)
        is_contrast = (g.get("group_tag") == "pure_catch_vs_valid_miss") or (final_scope == "all")
        g_list = []
        for comp, adv in zip(g["completions"], advs):
            cids = comp["sampled_token_ids"]
            g_list.append((pids, cids, float(adv), gsz, is_contrast))
            n_flat += 1
        grouped_rows.append(g_list)

    # Pack batches: if group_paired=True, NEVER split a group across optimizer steps (100% sibling pairing!)
    batches: list[list[tuple[list[int], list[int], float, int, bool]]] = []
    if group_paired:
        cur: list[tuple[list[int], list[int], float, int, bool]] = []
        for g_list in grouped_rows:
            if cur and len(cur) + len(g_list) > grad_accum and len(cur) >= max(4, grad_accum - 2):
                batches.append(cur)
                cur = []
            cur.extend(g_list)
            if len(cur) >= grad_accum:
                batches.append(cur)
                cur = []
        if cur:
            batches.append(cur)
    else:
        flat_rows = [r for gl in grouped_rows for r in gl]
        for i in range(0, len(flat_rows) - grad_accum + 1, grad_accum):
            batches.append(flat_rows[i : i + grad_accum])

    total_steps = len(batches)
    mid_step = max(1, total_steps // 2)
    print(
        f"[G4 GRPO PREFLIGHT] train_groups={len(grouped_rows)} flat_completions={n_flat} "
        f"total_steps={total_steps} grad_accum~={grad_accum} group_paired={group_paired} "
        f"final_weight={final_weight} ({final_scope}) final_marker_ids={final_marker_ids} kl_beta={kl_beta}",
        flush=True,
    )

    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.01, betas=(0.9, 0.999),
    )

    saved_labels: list[str] = []
    step_logs = []
    global_step = 0
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    for batch in batches:
        # Exact Halo `offline_loss_normalizer` for `loss_type == "grpo"`: sum(1 / group_size)
        step_denom = sum(1.0 / float(r[3]) for r in batch)
        opt.zero_grad(set_to_none=True)
        step_loss_val = step_kl_val = 0.0

        for pids, cids, adv, gsz, is_contrast in batch:
            full_ids = pids + cids
            p_len = len(pids)
            n_sup = len(cids)
            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
            target = inp[0, p_len:]  # [n_sup]

            # Per-token weights: optional final-channel emphasis (normalized to sum=1.0 per row!)
            tok_w = torch.ones(n_sup, dtype=torch.float32, device="cuda:0")
            if final_weight > 1.0 and is_contrast:
                f_pos = _find_subseq(cids, final_marker_ids)
                if f_pos >= 0:
                    tok_w[f_pos:] = final_weight
            tok_w = tok_w / tok_w.sum().clamp(min=1.0)

            # 1. Frozen reference hidden states (disable_adapter() + no_grad)
            h_ref = None
            if kl_beta != 0.0:
                model.eval()
                with torch.no_grad(), model.disable_adapter():
                    rh = backbone(input_ids=inp, use_cache=False).last_hidden_state
                    h_ref = rh[0, p_len - 1 : len(full_ids) - 1, :].detach()
                    del rh
                model.train()

            # 2. Policy hidden states
            sh = backbone(input_ids=inp, use_cache=False).last_hidden_state
            h_pol = sh[0, p_len - 1 : len(full_ids) - 1, :]
            h_leaf = h_pol.detach().requires_grad_(True)

            row_group_scale = (1.0 / float(gsz)) / step_denom
            for a in range(0, n_sup, chunk_sz):
                b = min(n_sup, a + chunk_sz)
                logits = lm_head(h_leaf[a:b]).float()
                log_p_all = F.log_softmax(logits, dim=-1)
                tok_lp = log_p_all.gather(-1, target[a:b].unsqueeze(-1)).squeeze(-1)
                # Exact Halo clamp_negative_advantage_logps
                tok_lp_eff = tok_lp.clamp(min=min_log_prob) if adv < 0.0 else tok_lp
                # Exact Halo prob_weighted: -(exp(logp) * adv)
                per_tok = -(torch.exp(tok_lp_eff) * adv)

                if kl_beta != 0.0 and h_ref is not None:
                    with torch.no_grad():
                        r_logits = lm_head(h_ref[a:b]).float()
                        r_lp_all = F.log_softmax(r_logits, dim=-1)
                        ref_lp = r_lp_all.gather(-1, target[a:b].unsqueeze(-1)).squeeze(-1)
                        # Exact Halo clamp_ref_logps (KL_LOGRATIO_CLAMP = 5.0)
                        ref_lp = torch.minimum(ref_lp, tok_lp_eff.detach() + kl_clamp)
                    per_tok_kl = torch.exp(ref_lp - tok_lp_eff) - (ref_lp - tok_lp_eff) - 1.0
                    per_tok = per_tok + kl_beta * per_tok_kl
                    step_kl_val += float(per_tok_kl.sum().item()) / (n_sup * len(batch))
                    del r_logits, r_lp_all, ref_lp, per_tok_kl

                chunk_loss = (per_tok * tok_w[a:b]).sum() * row_group_scale
                step_loss_val += float(chunk_loss.item())
                chunk_loss.backward()
                del logits, log_p_all, tok_lp, tok_lp_eff, per_tok, chunk_loss

            h_pol.backward(h_leaf.grad)
            del sh, h_pol, h_leaf, h_ref, inp, tok_w

        cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        global_step += 1
        rec = {
            "step": global_step,
            "lr": round(cur_lr, 8),
            "loss": round(step_loss_val, 5),
            "kl": round(step_kl_val, 5),
            "grad_norm": round(gn, 3),
            "elapsed_s": round(time.time() - t_tr0, 1),
        }
        step_logs.append(rec)
        if global_step <= 5 or global_step % 5 == 0 or global_step == total_steps:
            print(f"[GRPO step {global_step:02d}/{total_steps}] {rec}", flush=True)
        if global_step == mid_step:
            lbl = f"checkpoint-{global_step}"
            _save_adapter(model, tok, out_root / lbl, parent_chain, {"step": global_step, **cfg})
            saved_labels.append(lbl)

    _save_adapter(model, tok, out_root / "final", parent_chain, {"step": global_step, **cfg})
    saved_labels.append("final")
    return {
        "mode": "grpo",
        "train_groups": len(grouped_rows),
        "flat_completions": n_flat,
        "steps": global_step,
        "saved_labels": saved_labels,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "train_sec": round(time.time() - t_tr0, 1),
        "step_logs": step_logs,
    }


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HOME", "/content/hf_cache")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    _ensure_deps()

    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.recompile_limit = 256

    tok_hf = os.environ["HF_TOKEN"]
    bucket_id = os.environ.get("V5_BUCKET_ID", "sidsri06/halo-runs")
    run_tag = os.environ["V5_RUN_TAG"]
    mode = os.environ["V5_TRAIN_MODE"]  # "sdpg" or "grpo"
    job_prefix = os.environ["V5_JOB_PREFIX"]  # e.g. v5_g4_jobs/v5_w2_sdpg_matched
    init_adapter = os.environ.get("V5_INIT_ADAPTER", "").strip()
    post_eval_prefix = os.environ.get("V5_POST_EVAL_PREFIX", "").strip()
    post_eval_specs = os.environ.get("V5_POST_EVAL_SPECS", "").strip()  # e.g. sdpg_c12=checkpoint-12,sdpg_fin=final

    cfg = {
        "run_tag": run_tag,
        "mode": mode,
        "init_model": os.environ.get("V5_INIT_MODEL", "unsloth/gpt-oss-20b-BF16"),
        "init_adapter": init_adapter,
        "lora_r": int(os.environ.get("V5_LORA_R", "64")),
        "lora_alpha": int(os.environ.get("V5_LORA_ALPHA", "128")),
        "lr": float(os.environ.get("V5_LR", "1e-5")),
        "grad_accum": int(os.environ.get("V5_GRAD_ACCUM", "8")),
        "warmup_steps": int(os.environ.get("V5_WARMUP_STEPS", "5")),
        "seed": int(os.environ.get("V5_SEED", "42")),
        "max_length": int(os.environ.get("V5_MAX_LENGTH", "28672")),
        "sdpg_beta_base": float(os.environ.get("V5_SDPG_BETA", "0.5")),
        "reference_kl_coef": float(os.environ.get("V5_REF_KL", "0.05")),
        "kl_beta": float(os.environ.get("V5_KL_BETA", "0.04")),
        "min_log_prob": float(os.environ.get("V5_MIN_LOG_PROB", "-3.0")),
        "group_paired": os.environ.get("V5_GROUP_PAIRED", "1") == "1",
        "final_weight": float(os.environ.get("V5_FINAL_WEIGHT", "1.0")),
        "final_weight_scope": os.environ.get("V5_FINAL_WEIGHT_SCOPE", "contrast"),
    }

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    api = HfApi(token=tok_hf)

    work = Path(f"/content/g4_train_{run_tag}")
    work.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(
        bucket_id=bucket_id,
        files=[
            (f"{job_prefix}/dataset.jsonl", str(work / "dataset.jsonl")),
            (f"{job_prefix}/split.json", str(work / "split.json")),
            ("v5_eval_assets/gpt-oss-harmony-verifier.jinja", str(work / "gpt-oss-harmony-verifier.jinja")),
            ("v5_eval_assets/peft_merge_fast.py", str(work / "peft_merge_fast.py")),
            ("v5_eval_assets/colab_g4_eval.py", str(work / "colab_g4_eval.py")),
        ],
    )

    rows = [json.loads(ln) for ln in (work / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    manifest = json.loads((work / "split.json").read_text(encoding="utf-8"))
    tr_rows, ev_rows = _apply_split_manifest(rows, manifest, cfg["seed"])

    eff_model = cfg["init_model"]
    parent_chain: list[str] = []
    tmp_merged = ""
    if init_adapter:
        local_init = _download_adapter_chain(api, bucket_id, init_adapter)
        cf = Path(local_init) / "parent_adapter_chain.json"
        if cf.is_file():
            parent_chain = list(json.loads(cf.read_text(encoding="utf-8")))
        parent_chain.append(init_adapter)
        sys.path.insert(0, str(work))
        from peft_merge_fast import materialize_model_if_adapter

        eff_model, did = materialize_model_if_adapter(local_init, f"init_{run_tag}", work_root=Path("/tmp/peft_init"))
        assert did, f"init_adapter failed merge: {init_adapter}"
        tmp_merged = eff_model

    tok = AutoTokenizer.from_pretrained(eff_model)
    tok.chat_template = (work / "gpt-oss-harmony-verifier.jinja").read_text(encoding="utf-8")

    print(f"[G4 TRAIN] Loading {eff_model} in bf16 with attn_implementation='flex_attention'...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        eff_model,
        dtype=torch.bfloat16,
        attn_implementation="flex_attention",
        low_cpu_mem_usage=True,
        device_map="cuda:0",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.train()

    adp_root = Path(f"/vol/adapters/{run_tag}")
    if mode == "sdpg":
        summary = train_sdpg(model, tok, tr_rows, ev_rows, cfg, adp_root, parent_chain)
    elif mode == "grpo":
        summary = train_grpo(model, tok, tr_rows, ev_rows, cfg, adp_root, parent_chain)
    else:
        raise ValueError(f"Unknown mode={mode}")

    # Upload all saved adapters + summary to HF bucket immediately
    for lbl in summary["saved_labels"]:
        _upload_dir(api, bucket_id, adp_root / lbl, f"adapters/{run_tag}/{lbl}")
    summary["total_sec"] = round(time.time() - t0, 1)
    sum_p = work / "train_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    api.batch_bucket_files(bucket_id=bucket_id, add=[(str(sum_p), f"{job_prefix}/train_summary.json")])
    print(f"\n=== G4 TRAIN COMPLETE ({run_tag}) in {summary['train_sec']}s (peak={summary['peak_vram_gb']} GB) ===", flush=True)

    # Free GPU completely before optional in-session Val150 evaluation!
    del model
    if tmp_merged:
        shutil.rmtree(tmp_merged, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()

    if post_eval_prefix and post_eval_specs:
        # Rewrite relative labels (e.g. sdpg_c12=checkpoint-12) -> /vol/adapters/<run_tag>/<label>
        parts = []
        for item in post_eval_specs.split(","):
            tag, lbl = item.split("=", 1)
            mref = lbl if lbl.startswith("/vol/") else f"/vol/adapters/{run_tag}/{lbl}"
            parts.append(f"{tag}={mref}")
        os.environ["V5_EVAL_PREFIX"] = post_eval_prefix
        os.environ["V5_ASSETS_PREFIX"] = "v5_eval_assets"
        os.environ["V5_PROMPTS_REL"] = "v5_eval_assets/val_prompts_pre_plus_diff.jsonl"
        os.environ["V5_MODELS_SPEC"] = ",".join(parts)
        os.environ["V5_SEEDS"] = os.environ.get("V5_POST_EVAL_SEEDS", "42")
        os.environ["V5_MAX_NEW_TOKENS"] = "3072"
        os.environ["V5_CONCURRENCY"] = "48"
        print(f"\n[G4 POST-EVAL] Launching Val150 eval in-session: {os.environ['V5_MODELS_SPEC']}", flush=True)
        res = subprocess.run([sys.executable, "-u", str(work / "colab_g4_eval.py")])
        if res.returncode != 0:
            raise RuntimeError(f"Post-train Val150 eval failed rc={res.returncode}")

    print(f"\n=== G4 TRAIN+EVAL PIPELINE COMPLETE ({run_tag}) in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
