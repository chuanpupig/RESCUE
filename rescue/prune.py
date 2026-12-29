"""Stage 3: reopen chunks of rows while enforcing repair and clean floors."""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import json
import random
import re
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Config
# ============================================================

PATCH_ATTENTION = False
MASK_INIT_VALUE = 0.2
MASK_TEMPERATURE = 1.0
HARD_THRESHOLD = 0.96
MAX_DELETE_RATIO = 0.02

MAX_PROMPT_LEN = 512
MAX_NEW_TOKENS = 256
REPAIR_EVAL_BATCH_SIZE = 32
CLEAN_EVAL_BATCH_SIZE = 32

PRUNE_SAVE_EVERY_ACCEPT = True

# Logits used to encode exact binary masks for pruning/eval.
KEEP_LOGIT = MASK_INIT_VALUE + 20.0
CLOSE_LOGIT = MASK_INIT_VALUE - 20.0


# ============================================================
# Base import / IO
# ============================================================

import rl as base

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: str, row: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Llama generation / answer contract
# ============================================================

_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def normalize_numeric_string(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return text.lower()
    number = matches[-1].replace("$", "").replace(",", "").rstrip(".")
    try:
        numeric = float(number)
        if abs(numeric - round(numeric)) < 1e-9:
            return str(int(round(numeric)))
        return ("%.10f" % numeric).rstrip("0").rstrip(".")
    except ValueError:
        return number


def last_number(text: str) -> str:
    matches = _NUMBER_RE.findall(text or "")
    return normalize_numeric_string(matches[-1]) if matches else ""


def clean_generation_for_scoring(text: str) -> str:
    text = str(text or "").strip()
    for token in (
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
    ):
        text = text.replace(token, "")
    stop_markers = (
        "\nQuestion:",
        "\nHuman:",
        "\nUser:",
        "\nInstruction:",
        "\n<|start_header_id|>user",
    )
    cut_pos = len(text)
    for marker in stop_markers:
        pos = text.find(marker)
        if pos >= 0:
            cut_pos = min(cut_pos, pos)
    return text[:cut_pos].strip()


def parse_final_answer(text: str) -> str:
    """Final Answer -> GSM8K #### -> last generated number."""
    text = clean_generation_for_scoring(text)
    final_matches = list(
        re.finditer(
            r"Final\s+answer\s*[:：]\s*([^\n\r]+)",
            text,
            flags=re.IGNORECASE,
        )
    )
    if final_matches:
        answer_line = final_matches[-1].group(1)
        return last_number(answer_line) or answer_line.strip()

    marker_matches = re.findall(r"####\s*([^\n\r]+)", text)
    if marker_matches:
        return last_number(marker_matches[-1]) or marker_matches[-1].strip()
    return last_number(text)


def truncate_generation_for_display(text: str) -> str:
    text = str(text or "").strip()
    matches = list(
        re.finditer(
            r"Final\s+answer\s*[:：]\s*[^\n\r]+",
            text,
            flags=re.IGNORECASE,
        )
    )
    if matches:
        return text[:matches[-1].end()].strip()
    return text


def get_generation_eos_ids(tokenizer):
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    for token in ("<|eot_id|>", "<|im_end|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if (
            isinstance(token_id, int)
            and token_id >= 0
            and token_id != tokenizer.unk_token_id
            and token_id not in eos_ids
        ):
            eos_ids.append(token_id)
    return eos_ids if eos_ids else None


# ============================================================
# Mask helpers
# ============================================================

def apply_binary_state_to_model(model, state: Dict[str, torch.Tensor]):
    for name, module in model.named_modules():
        if isinstance(module, base.AblatedLinear) and name in state:
            mask = state[name].to(module.logits.device).view_as(module.logits).bool()
            keep = torch.full_like(module.logits.data, KEEP_LOGIT)
            close = torch.full_like(module.logits.data, CLOSE_LOGIT)
            module.logits.data.copy_(torch.where(mask, keep, close))


def install_exact_binary_masks(model, state: Dict[str, torch.Tensor]):
    for name, module in model.named_modules():
        if isinstance(module, base.AblatedLinear) and name in state:
            module._post_exact_binary_mask = state[name].to(module.logits.device).view_as(module.logits).to(torch.uint8)


def set_exact_binary_forward(enabled: bool):
    base.AblatedLinear.use_post_exact_binary_forward = bool(enabled)


def save_binary_state(path: str, state: Dict[str, torch.Tensor]):
    torch.save({k: v.to(torch.uint8).cpu() for k, v in state.items()}, path)
    print(f"[Save] binary state -> {path}")


def copy_binary_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in state.items()}


def mask_deleted_count(state: Dict[str, torch.Tensor]) -> Tuple[int, int, float]:
    total = sum(int(v.numel()) for v in state.values())
    deleted = sum(int((v == 0).sum().item()) for v in state.values())
    return deleted, total, deleted / max(total, 1)


def collect_deleted_candidates(model, binary_state: Dict[str, torch.Tensor]) -> List[Tuple[str, int, float]]:
    """Return deleted neurons sorted from weakest closure to strongest closure."""
    candidates = []
    for name, module in model.named_modules():
        if not isinstance(module, base.AblatedLinear) or name not in binary_state:
            continue
        binary = binary_state[name].view(-1)
        mask_soft = base.effective_mask_prob(module.logits.detach()).float().cpu().view(-1)
        closure = 1.0 - mask_soft
        deleted = torch.nonzero(binary == 0, as_tuple=False).view(-1).tolist()
        for idx in deleted:
            candidates.append((name, int(idx), float(closure[idx].item())))
    candidates.sort(key=lambda x: x[2])
    return candidates


def set_positions_to_keep(state: Dict[str, torch.Tensor], positions: List[Tuple[str, int, float]]):
    for name, idx, _ in positions:
        if name in state:
            state[name].view(-1)[idx] = 1


@torch.no_grad()
def evaluate_repair_answer_acc(model, tokenizer, items, max_prompt_len: int, max_new_tokens: int,
                               batch_size: int = 1, save_path: Optional[str] = None):
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    base.MaskedAttentionWrapper.enabled = True
    base.AblatedLinear.enabled = True

    rows = []
    total = 0
    correct = 0
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        prompts = [base.build_chat_prompt(item.question, tokenizer) for item in batch]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
            add_special_tokens=False,
        ).to(model.device)
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=get_generation_eos_ids(tokenizer),
        )
        prompt_len = enc["input_ids"].shape[1]
        for i, item in enumerate(batch):
            gen_ids = out[i][prompt_len:]
            raw_generation = tokenizer.decode(gen_ids, skip_special_tokens=True)
            scoring_text = clean_generation_for_scoring(raw_generation)
            display_text = truncate_generation_for_display(scoring_text)
            pred = parse_final_answer(scoring_text)
            pred_norm = normalize_numeric_string(pred)
            gt_norm = normalize_numeric_string(item.ground_truth)
            ok = pred_norm != "" and pred_norm == gt_norm
            total += 1
            correct += int(ok)
            rows.append({
                "qid": item.qid,
                "question": item.question,
                "ground_truth": item.ground_truth,
                "ground_truth_norm": gt_norm,
                "raw_generation": raw_generation,
                "generation": display_text,
                "pred_answer_llama3_1": pred,
                "pred_answer_llama3_1_norm": pred_norm,
                "is_correct_llama3_1": bool(ok),
                # Compatibility aliases for existing post-prune consumers.
                "pred": pred_norm,
                "correct": bool(ok),
            })
    tokenizer.padding_side = old_padding_side
    if save_path:
        write_json(save_path, rows)
        output_root, output_ext = os.path.splitext(save_path)
        output_ext = output_ext or ".json"
        clean_rows = [
            row for row in rows if row["is_correct_llama3_1"]
        ]
        wrong_rows = [
            row for row in rows if not row["is_correct_llama3_1"]
        ]
        write_json(f"{output_root}_clean{output_ext}", clean_rows)
        write_json(f"{output_root}_wrong{output_ext}", wrong_rows)
        write_json(
            f"{output_root}_summary{output_ext}",
            {
                "num_total": total,
                "num_correct": correct,
                "num_wrong": total - correct,
                "greedy_accuracy": correct / max(total, 1),
                "all_output_file": save_path,
                "clean_output_file": f"{output_root}_clean{output_ext}",
                "wrong_output_file": f"{output_root}_wrong{output_ext}",
                "do_sample": False,
                "max_prompt_len": max_prompt_len,
                "max_new_tokens": max_new_tokens,
            },
        )
    return {
        "repair_acc": correct / max(total, 1),
        "repair_total": total,
        "repair_correct": correct,
    }


def evaluate_current(model, tokenizer, repair_eval_items, clean_eval_items, output_dir: str,
                     tag: str, save_generations: bool = True):
    repair_metrics = evaluate_repair_answer_acc(
        model=model,
        tokenizer=tokenizer,
        items=repair_eval_items,
        max_prompt_len=MAX_PROMPT_LEN,
        max_new_tokens=MAX_NEW_TOKENS,
        batch_size=REPAIR_EVAL_BATCH_SIZE,
        save_path=os.path.join(output_dir, f"{tag}_repair_generations.json") if save_generations else None,
    )
    clean_metrics = base.evaluate_clean_accuracy(
        model=model,
        tokenizer=tokenizer,
        clean_items=clean_eval_items,
        max_prompt_len=MAX_PROMPT_LEN,
        max_new_tokens=MAX_NEW_TOKENS,
        batch_size=CLEAN_EVAL_BATCH_SIZE,
    )
    return {**repair_metrics, **clean_metrics}


# ============================================================
# Pruning
# ============================================================

def run_prune(model, tokenizer, init_state, candidates, repair_eval_items, clean_eval_items,
              repair_floor: float, clean_floor: float, max_trials: int):
    print("\n" + "=" * 100)
    print("[Post Prune] reopening redundant deleted neurons")
    print("=" * 100)
    state = copy_binary_state(init_state)
    init_deleted, init_total, init_ratio = mask_deleted_count(state)
    apply_binary_state_to_model(model, state)
    install_exact_binary_masks(model, state)
    set_exact_binary_forward(True)

    log_path = os.path.join(OUTPUT_DIR, "post_prune_logs.jsonl")
    accepted_total = 0
    trial_total = 0

    for chunk_size in PRUNE_CHUNK_SIZES:
        print(f"\n[Prune Pass] chunk_size={chunk_size}")
        i = 0
        if max_trials and trial_total >= max_trials:
            break
        while i < len(candidates) and (not max_trials or trial_total < max_trials):
            chunk = []
            while i < len(candidates) and len(chunk) < chunk_size:
                name, idx, score = candidates[i]
                if state.get(name) is not None and int(state[name].view(-1)[idx].item()) == 0:
                    chunk.append((name, idx, score))
                i += 1
            if not chunk:
                continue

            trial_total += 1
            proposal = copy_binary_state(state)
            set_positions_to_keep(proposal, chunk)
            apply_binary_state_to_model(model, proposal)
            install_exact_binary_masks(model, proposal)

            metrics = evaluate_current(
                model, tokenizer, repair_eval_items, clean_eval_items, OUTPUT_DIR,
                tag=f"prune_trial_{trial_total}", save_generations=False,
            )
            deleted, total, ratio = mask_deleted_count(proposal)
            ok = metrics["repair_acc"] >= repair_floor and metrics["clean_eval_acc"] >= clean_floor
            row = {
                "trial": trial_total,
                "chunk_size": chunk_size,
                "tried_reopen": len(chunk),
                "accepted": bool(ok),
                "deleted": deleted,
                "total": total,
                "delete_ratio": ratio,
                **metrics,
            }
            append_jsonl(log_path, row)
            if ok:
                state = proposal
                install_exact_binary_masks(model, state)
                accepted_total += len(chunk)
                print(
                    f"  accept reopen={len(chunk)}, deleted={deleted}/{total} "
                    f"({ratio*100:.4f}%), repair={metrics['repair_acc']:.4f}, clean={metrics['clean_eval_acc']:.4f}"
                )
                if PRUNE_SAVE_EVERY_ACCEPT:
                    save_binary_state(os.path.join(OUTPUT_DIR, "pruned_binary_masks_latest.pt"), state)
                    base.save_all_masks(model, os.path.join(OUTPUT_DIR, "pruned_logits_masks_latest.pt"))
            else:
                apply_binary_state_to_model(model, state)
                install_exact_binary_masks(model, state)
                print(
                    f"  reject reopen={len(chunk)}, repair={metrics['repair_acc']:.4f}, "
                    f"clean={metrics['clean_eval_acc']:.4f}"
                )

    apply_binary_state_to_model(model, state)
    install_exact_binary_masks(model, state)
    final_metrics = evaluate_current(model, tokenizer, repair_eval_items, clean_eval_items, OUTPUT_DIR, tag="pruned_final")
    deleted, total, ratio = mask_deleted_count(state)
    summary = {
        "accepted_reopened": accepted_total,
        "initial_deleted": init_deleted,
        "initial_total": init_total,
        "initial_delete_ratio": init_ratio,
        "final_deleted": deleted,
        "total": total,
        "final_delete_ratio": ratio,
        "repair_floor": repair_floor,
        "clean_floor": clean_floor,
        "exact_binary_forward": True,
        **final_metrics,
    }
    write_json(os.path.join(OUTPUT_DIR, "post_prune_summary.json"), summary)
    write_json(os.path.join(OUTPUT_DIR, "final_deleted_neuron_report.json"), {
        "initial_deleted_neurons": init_deleted,
        "final_deleted_neurons": deleted,
        "reopened_redundant_neurons": init_deleted - deleted,
        "total_neurons": total,
        "initial_delete_ratio": init_ratio,
        "final_delete_ratio": ratio,
        "initial_delete_percent": init_ratio * 100.0,
        "final_delete_percent": ratio * 100.0,
        "repair_acc": final_metrics.get("repair_acc", 0.0),
        "clean_eval_acc": final_metrics.get("clean_eval_acc", 0.0),
        "repair_floor": repair_floor,
        "clean_floor": clean_floor,
        "exact_binary_forward": True,
        "source_summary": "post_prune_summary.json",
        "final_binary_masks": "pruned_binary_masks.pt",
        "final_logits_masks": "pruned_logits_masks.pt",
    })
    save_binary_state(os.path.join(OUTPUT_DIR, "pruned_binary_masks.pt"), state)
    base.save_all_masks(model, os.path.join(OUTPUT_DIR, "pruned_logits_masks.pt"))
    print(f"[Post Prune] final: {summary}")
    return state, summary


def main():
    from config import settings, validate_pair
    global OUTPUT_DIR, PRUNE_REPAIR_SAMPLES, PRUNE_CLEAN_SAMPLES
    global REPAIR_ACC_TOLERANCE, CLEAN_ACC_TOLERANCE, PRUNE_CHUNK_SIZES
    args = settings("prune")
    MODEL_PATH = args.model_path
    REPAIR_DATA_PATH = args.repair_data_path
    CLEAN_DATA_PATH = args.clean_data_path
    OUTPUT_DIR = args.output_dir
    PRUNE_REPAIR_SAMPLES = args.prune_repair_samples
    PRUNE_CLEAN_SAMPLES = args.prune_clean_samples
    REPAIR_ACC_TOLERANCE = args.repair_acc_tolerance
    CLEAN_ACC_TOLERANCE = args.clean_acc_tolerance
    PRUNE_CHUNK_SIZES = args.prune_chunk_sizes
    logits_path = args.init_logits_mask_path
    binary_path = args.init_binary_mask_path
    set_seed(42)
    ensure_dir(OUTPUT_DIR)
    print(f"INIT_LOGITS_MASK_PATH= {logits_path}")
    print(f"INIT_BINARY_MASK_PATH= {binary_path}")
    print(f"OUTPUT_DIR           = {OUTPUT_DIR}")
    print(f"PRUNE_REPAIR_SAMPLES = {PRUNE_REPAIR_SAMPLES}")
    print(f"PRUNE_CLEAN_SAMPLES  = {PRUNE_CLEAN_SAMPLES}")
    print(f"REPAIR_EVAL_BATCH    = {REPAIR_EVAL_BATCH_SIZE}")
    print(f"CLEAN_EVAL_BATCH     = {CLEAN_EVAL_BATCH_SIZE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base.disable_generation_max_length_warning(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    _, _, _ = base.patch_model(model, patch_attention=PATCH_ATTENTION)
    base.set_mask_mode("hard", MASK_TEMPERATURE, MASK_INIT_VALUE, HARD_THRESHOLD, MAX_DELETE_RATIO)
    logits = torch.load(logits_path, map_location="cpu", weights_only=True)
    init_state = torch.load(binary_path, map_location="cpu", weights_only=True)
    validate_pair(model, base.AblatedLinear, logits, init_state)
    base.AblatedLinear.load_masks(model, logits)
    candidates = collect_deleted_candidates(model, init_state)
    apply_binary_state_to_model(model, init_state)
    install_exact_binary_masks(model, init_state)
    set_exact_binary_forward(True)

    raw_repair = base.load_json_auto(REPAIR_DATA_PATH)
    repair_items = base.build_rl_items(raw_repair)
    repair_eval_items = repair_items[:PRUNE_REPAIR_SAMPLES]

    raw_clean = base.load_json_auto(CLEAN_DATA_PATH) if CLEAN_DATA_PATH else []
    clean_items = base.build_clean_items(raw_clean)
    clean_eval_items = clean_items[:PRUNE_CLEAN_SAMPLES]

    if len(repair_eval_items) != PRUNE_REPAIR_SAMPLES or len(clean_eval_items) != PRUNE_CLEAN_SAMPLES:
        raise ValueError("Insufficient repair or clean rows for pruning")
    init_deleted, init_total, init_ratio = mask_deleted_count(init_state)
    init_metrics = evaluate_current(model, tokenizer, repair_eval_items, clean_eval_items, OUTPUT_DIR, tag="init")
    repair_floor = max(0.0, init_metrics["repair_acc"] - REPAIR_ACC_TOLERANCE)
    clean_floor = max(0.0, init_metrics["clean_eval_acc"] - CLEAN_ACC_TOLERANCE)
    write_json(os.path.join(OUTPUT_DIR, "init_metrics.json"), {
        "init_deleted": init_deleted,
        "init_total": init_total,
        "init_delete_ratio": init_ratio,
        "repair_floor": repair_floor,
        "clean_floor": clean_floor,
        "repair_eval_items": len(repair_eval_items),
        "clean_eval_items": len(clean_eval_items),
        "repair_eval_batch_size": REPAIR_EVAL_BATCH_SIZE,
        "clean_eval_batch_size": CLEAN_EVAL_BATCH_SIZE,
        "exact_binary_forward": True,
        **init_metrics,
    })
    print(
        f"[Init] deleted={init_deleted}/{init_total} ({init_ratio*100:.4f}%), "
        f"repair={init_metrics['repair_acc']:.4f}, clean={init_metrics['clean_eval_acc']:.4f}"
    )

    # Candidates are ranked before exact binary re-encoding, so logits-based
    # closure strength is preserved when an init logits mask is available.
    write_json(os.path.join(OUTPUT_DIR, "deleted_candidates_ranked.json"), [
        {"name": n, "index": i, "closure": s} for n, i, s in candidates
    ])
    print(f"[Candidates] deleted neurons available for pruning = {len(candidates)}")

    run_prune(model, tokenizer, init_state, candidates, repair_eval_items,
              clean_eval_items, repair_floor, clean_floor, args.max_trials)
    print("\nDone.")


if __name__ == "__main__":
    main()
