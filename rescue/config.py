"""Paths and defaults for the four independent GSM8K stages."""
import json
from pathlib import Path
from types import SimpleNamespace

MODEL = "/path/to/Meta-Llama-3.1-8B-Instruct"
JUDGE = "/path/to/Qwen2.5-14B-Instruct"
REPAIR = "data/repair.json"
CLEAN = "data/clean.json"
OUTPUT = Path("outputs")

# Choose a checkpoint after inspecting the preceding stage.
SFT_MASK = "best_hard_sft"
RL_MASK = "epoch_03_hard"
PRUNED_MASK = "pruned_binary_masks.pt"

SFT = dict(
    eval_repair_samples=50,
    train_clean_samples=10,
    eval_clean_samples=50,
    per_device_batch=2,
    clean_batch_size=2,
    num_epochs=10,
    lr=0.001,
    hard_threshold=0.96,
    max_delete_ratio=0.03,
    clean_nll_weight=1.0,
    sparsity_weight_mlp=0.01,
)

RL = dict(
    eval_samples=50,
    train_clean_samples=100,
    eval_clean_samples=50,
    num_epochs=3,
    lr=0.0005,
    group_size=4,
    temperature=0.7,
    top_p=0.9,
    judge_batch_size=16,
    repair_grad_accum_steps=8,
    sft_init_hard_threshold=0.96,
    sft_init_max_delete_ratio=0.03,
    delete_ratio_schedule=[0.025, 0.02],
    soft_repair_floor=0.45,
    soft_clean_floor=0.9,
    answer_reward_weight=2.0,
    reasoning_reward_weight=1.0,
    anchor_weight=0.01,
    clean_grad_weight_when_ok=0.08,
    clean_grad_weight_recovery=0.25,
)

PRUNE = dict(
    prune_repair_samples=100,
    prune_clean_samples=100,
    repair_acc_tolerance=0.05,
    clean_acc_tolerance=0.05,
    prune_chunk_sizes=[256, 128, 64, 32],
    max_trials=28,
)

TUNE = dict(
    train_repair_samples=155,
    eval_repair_samples=50,
    train_clean_samples=100,
    eval_clean_samples=50,
    num_epochs=3,
    lr=0.0001,
    weight_decay=0.0,
    max_prompt_len=512,
    max_total_len=768,
    max_new_tokens=256,
    final_answer_weight=3.0,
    train_micro_batch_size=4,
    eval_batch_size=32,
    seed=42,
    mask_threshold=0.5,
    circuit_from='closed',
    mask_value_type='auto',
    mask_init_value=0.2,
    mask_temperature=1.0,
    hard_threshold=0.97,
    max_delete_ratio=0.015,
    prefer_binary_companion=True,
    target_modules='gate_proj,up_proj,down_proj',
    patch_attention=False,
    clean_protection=False,
    clean_nll_weight=0.1,
    eval_train_repair=False,
    save_epoch_deltas=False,
    gradient_checkpointing=True,
    torch_dtype='bf16',
    json_min_frequency=1,
)

def settings(stage):
    options = dict({"sft": SFT, "rl": RL, "prune": PRUNE, "tune": TUNE}[stage])
    dest = Path(OUTPUT) / stage
    options.update(model_path=MODEL, output_dir=str(dest), clean_data_path=CLEAN)
    options["rl_data_path" if stage == "rl" else "repair_data_path"] = REPAIR
    if stage == "rl":
        options["judge_model_path"] = JUDGE
    if stage in ("rl", "prune"):
        prefix = Path(OUTPUT) / ("sft" if stage == "rl" else "rl")
        mask = SFT_MASK if stage == "rl" else RL_MASK
        key = "init_mask_path" if stage == "rl" else "init_logits_mask_path"
        options[key] = str(prefix / f"{mask}_logits_masks.pt")
        options["init_binary_mask_path"] = str(prefix / f"{mask}_binary_masks.pt")
    if stage == "tune":
        options["mask_path"] = str(Path(OUTPUT) / "prune" / PRUNED_MASK)

    for key, path in options.items():
        if key.endswith("_path") and key not in ("model_path", "judge_model_path"):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Check rescue/config.py: {path}")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "stage_args.json").open("x") as f:
        json.dump(options, f, indent=2)
    return SimpleNamespace(**options)


def validate_pair(model, wrapper, logits, binary):
    import torch
    shapes = {k: m.logits.shape for k, m in model.named_modules() if isinstance(m, wrapper)}
    if not shapes or set(shapes) != set(logits) or set(shapes) != set(binary):
        raise ValueError("Mask keys must exactly cover the patched MLP projections")
    for k, shape in shapes.items():
        x, b = logits[k], binary[k]
        if x.shape != shape or b.shape != shape:
            raise ValueError(f"Wrong mask dimensions for {k}")
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError(f"Invalid logits for {k}")
        if not ((b == 0) | (b == 1)).all():
            raise ValueError(f"Non-binary mask for {k}")
    if not any((b == 0).any() for b in binary.values()):
        raise ValueError("Empty circuit: no deleted rows")
