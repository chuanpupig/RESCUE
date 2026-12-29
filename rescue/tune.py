"""Stage 4: fit row deltas on the original model and merge the best checkpoint."""

import json
import math
import os
import random
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Reduce CUDA allocator fragmentation when evaluation follows training.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from scoring import extract_ground_truth, normalize_text, safe_get, score_generation


DEFAULT_MLP_TARGETS = ["gate_proj", "up_proj", "down_proj"]
MASK_FILE_PRIORITY = [
    # Llama post-RL pruning outputs.
    "pruned_binary_masks.pt",
    "pruned_binary_masks_latest.pt",
    # Compatible Llama hard-mask fallbacks.
    "best_hard_binary_masks.pt",
    "last_feasible_reopen_hard_binary_masks.pt",
    "final_hard_binary_masks.pt",
    "latest_no_rollback_hard_binary_masks.pt",
    "final_search_hard_binary_masks.pt",
    "initial_hard_binary_masks.pt",
    # Warmup outputs.
    "best_hard_sft_binary_masks.pt",
    "best_hard_sft_generation_binary_masks.pt",
    "final_hard_sft_binary_masks.pt",
    # Fall back to logits if no exact binary mask exists.
    "best_hard_logits_masks.pt",
    "final_hard_logits_masks.pt",
    "latest_no_rollback_hard_logits_masks.pt",
    "final_search_hard_logits_masks.pt",
    "initial_hard_logits_masks.pt",
    "best_hard_sft_logits_masks.pt",
    "best_hard_sft_generation_logits_masks.pt",
    "final_hard_sft_logits_masks.pt",
]


@dataclass
class RepairItem:
    qid: Any
    question: str
    ground_truth: str
    target_text: str
    type_name: str = ""


@dataclass
class CleanItem:
    qid: Any
    question: str
    target_text: str
    ground_truth: str


class RowSubsetLinear(nn.Module):
    """Frozen Linear plus trainable deltas on selected output rows only."""

    def __init__(self, original_layer: nn.Linear, active_indices: torch.Tensor, train_bias: bool = True):
        super().__init__()
        if active_indices.numel() <= 0:
            raise ValueError("RowSubsetLinear requires at least one active row.")
        self.original_layer = original_layer
        for param in self.original_layer.parameters():
            param.requires_grad = False

        device = original_layer.weight.device
        active_indices = active_indices.detach().long().cpu().unique(sorted=True)
        self.register_buffer("active_indices", active_indices.to(device), persistent=True)
        self.delta_weight = nn.Parameter(
            torch.zeros(
                active_indices.numel(),
                original_layer.in_features,
                dtype=torch.float32,
                device=device,
            )
        )
        if train_bias and original_layer.bias is not None:
            self.delta_bias = nn.Parameter(torch.zeros(active_indices.numel(), dtype=torch.float32, device=device))
        else:
            self.delta_bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.original_layer(x)
        delta = F.linear(
            x.to(self.delta_weight.dtype),
            self.delta_weight,
            self.delta_bias,
        ).to(base.dtype)
        idx = self.active_indices.to(base.device)
        out = base.clone()
        out[..., idx] = out[..., idx] + delta
        return out

    def merge(self) -> nn.Linear:
        idx = self.active_indices.to(self.original_layer.weight.device)
        self.original_layer.weight.data[idx] += self.delta_weight.detach().to(
            self.original_layer.weight.device,
            dtype=self.original_layer.weight.dtype,
        )
        if self.delta_bias is not None and self.original_layer.bias is not None:
            self.original_layer.bias.data[idx] += self.delta_bias.detach().to(
                self.original_layer.bias.device,
                dtype=self.original_layer.bias.dtype,
            )
        return self.original_layer


def build_config() -> SimpleNamespace:
    from config import settings
    args = settings("tune")
    if args.train_micro_batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("batch sizes must be positive.")
    if args.train_repair_samples <= 0 or args.eval_repair_samples <= 0:
        raise ValueError("repair split sizes must be positive.")
    if args.clean_nll_weight < 0:
        raise ValueError("clean_nll_weight must be non-negative.")
    if not os.path.exists(args.mask_path):
        raise FileNotFoundError(f"mask_path does not exist: {args.mask_path}")
    if not 0.0 < args.hard_threshold < 1.0:
        raise ValueError("hard_threshold must be in (0, 1).")
    if not 0.0 <= args.max_delete_ratio <= 1.0:
        raise ValueError("max_delete_ratio must be in [0, 1].")
    args.original_mask_path = args.mask_path
    args.mask_path = resolve_mask_path(args.mask_path, args.prefer_binary_companion)
    return args


def resolve_mask_path(mask_path: str, prefer_binary_companion: bool = True) -> str:
    """Resolve SFT/RL output dirs and logits files to an actual mask file."""
    if os.path.isdir(mask_path):
        for fname in MASK_FILE_PRIORITY:
            candidate = os.path.join(mask_path, fname)
            if os.path.exists(candidate):
                print(f"[Mask Resolve] directory -> {candidate}")
                return candidate
        epoch_binary = sorted(
            os.path.join(mask_path, name)
            for name in os.listdir(mask_path)
            if re.match(r"epoch_\d+_hard_binary_masks\.pt$", name)
        )
        if epoch_binary:
            print(f"[Mask Resolve] directory latest epoch binary -> {epoch_binary[-1]}")
            return epoch_binary[-1]
        epoch_logits = sorted(
            os.path.join(mask_path, name)
            for name in os.listdir(mask_path)
            if re.match(r"epoch_\d+_hard_logits_masks\.pt$", name)
        )
        if epoch_logits:
            print(f"[Mask Resolve] directory latest epoch logits -> {epoch_logits[-1]}")
            return epoch_logits[-1]
        json_masks = [
            name for name in os.listdir(mask_path)
            if name.endswith(".json")
        ]
        if json_masks:
            print(f"[Mask Resolve] JSON mask directory -> {mask_path}")
            return mask_path
        raise FileNotFoundError(f"No known RESCUE SFT/RL mask file found in {mask_path}")

    if not prefer_binary_companion:
        return mask_path

    dirname = os.path.dirname(mask_path)
    basename = os.path.basename(mask_path)
    companion_names = []
    if "logits_masks" in basename:
        companion_names.append(basename.replace("logits_masks", "binary_masks"))
    if "_logits_" in basename:
        companion_names.append(basename.replace("_logits_", "_binary_"))
    for companion in companion_names:
        candidate = os.path.join(dirname, companion)
        if os.path.exists(candidate):
            print(f"[Mask Resolve] logits companion binary -> {candidate}")
            return candidate
    return mask_path


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: str, row: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_json_auto(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return data["results"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported json format: {path}")


def build_chat_prompt(question: str, tokenizer) -> str:
    system_prompt = (
        "Solve the following grade-school math problem.\n"
        "Use concise reasoning. Do not write an introduction. Do not use Markdown headings.\n"
        "Track the changing quantities carefully.\n"
        "Your response must follow this exact format:\n\n"
        "Reasoning:\n"
        "1. <short calculation>\n"
        "2. <short calculation>\n"
        "3. <short calculation>\n"
        "4. <short calculation>\n"
        "Final Answer: <only one number>\n\n"
        "Stop immediately after the Final Answer line."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question.strip()},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{question.strip()}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def force_final_answer_in_target(text: str, answer: str) -> str:
    """Keep the rationale but make its supervised final line unambiguous."""
    text = normalize_text(text)
    if not answer:
        return text
    text = re.sub(
        r"\n?\s*Final\s+answer\s*[:：]\s*[^\n\r]+",
        "",
        text,
        flags=re.IGNORECASE,
    ).rstrip()
    text = re.sub(r"\n?\s*####\s*[^\n\r]+", "", text).rstrip()
    return f"{text}\nFinal Answer: {answer}".strip()


def select_repair_target(row: Dict[str, Any]) -> str:
    target = normalize_text(
        safe_get(
            row,
            [
                "corrected_reasoning",
                "corrected_response",
                "repair_response",
                "solution",
                "target",
                "reasoning",
            ],
        )
    )
    answer = extract_ground_truth(row)
    if not target:
        return f"Final Answer: {answer}" if answer else ""
    return force_final_answer_in_target(target, answer)


def select_clean_target(row: Dict[str, Any]) -> str:
    response = normalize_text(
        safe_get(
            row,
            [
                "clean_response",
                "model_response",
                "response",
                "generation",
                "solution",
                "corrected_reasoning",
                "reasoning",
                "target",
            ],
        )
    )
    answer = extract_ground_truth(row)
    if response:
        return force_final_answer_in_target(response, answer)
    return f"Final Answer: {answer}" if answer else ""


def build_repair_items(rows: Sequence[Dict[str, Any]], type_name: str) -> List[RepairItem]:
    items = []
    for index, row in enumerate(rows):
        question = normalize_text(safe_get(row, ["question", "prompt"]))
        ground_truth = extract_ground_truth(row)
        target = select_repair_target(row)
        if question and ground_truth and target:
            items.append(RepairItem(safe_get(row, ["id", "qid"], index), question, ground_truth, target, type_name))
    return items


def build_clean_items(rows: Sequence[Dict[str, Any]]) -> List[CleanItem]:
    items = []
    for index, row in enumerate(rows):
        question = normalize_text(safe_get(row, ["question", "prompt"]))
        ground_truth = extract_ground_truth(row)
        target = select_clean_target(row)
        if question and ground_truth and target:
            items.append(CleanItem(safe_get(row, ["id", "qid"], index), question, target, ground_truth))
    return items


def build_flat_repair_splits(
    data: Sequence[Dict[str, Any]],
    train_count: int,
    eval_count: int,
) -> Tuple[List[RepairItem], List[RepairItem]]:
    expected = train_count + eval_count
    if len(data) < expected:
        raise ValueError(f"Expected at least {expected} rows, found {len(data)}.")
    train_items = build_repair_items(data[:train_count], "repair_train")
    eval_items = build_repair_items(data[train_count:train_count + eval_count], "repair_eval")
    if len(train_items) != train_count:
        raise ValueError(f"Invalid train repair rows: built {len(train_items)}/{train_count}.")
    if len(eval_items) != eval_count:
        raise ValueError(f"Invalid eval repair rows: built {len(eval_items)}/{eval_count}.")
    return train_items, eval_items


def chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def make_repair_batches(train_items: Sequence[RepairItem], batch_size: int) -> List[List[RepairItem]]:
    shuffled = list(train_items)
    random.shuffle(shuffled)
    return [list(batch) for batch in chunks(shuffled, batch_size)]


def truncate_generation_for_display(text: str) -> str:
    text = normalize_text(text)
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


def get_model_input_device(model):
    device = getattr(model, "device", None)
    return device if device is not None else next(model.parameters()).device


def tokenize_supervised_batch(
    tokenizer,
    items: Sequence[Any],
    max_prompt_len: int,
    max_total_len: int,
    final_answer_weight: float,
    device,
) -> Dict[str, torch.Tensor]:
    input_rows, label_rows, weight_rows = [], [], []
    eos = tokenizer.eos_token or ""
    for item in items:
        prompt = build_chat_prompt(item.question, tokenizer)
        target = normalize_text(item.target_text)
        if eos and not target.endswith(eos):
            target = target + eos
        target_for_final = normalize_text(item.target_text)
        final_match = re.search(r"Final\s+[Aa]nswer\s*[:：]", target_for_final)
        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=max_prompt_len,
        )["input_ids"]
        max_target_len = max(1, max_total_len - len(prompt_ids))
        target_ids = tokenizer(
            target,
            add_special_tokens=False,
            truncation=True,
            max_length=max_target_len,
        )["input_ids"]
        target_weights = [1.0] * len(target_ids)
        if final_match is not None and final_answer_weight > 1.0:
            final_prefix_ids = tokenizer(
                target_for_final[:final_match.start()],
                add_special_tokens=False,
            )["input_ids"]
            final_start = min(len(final_prefix_ids), len(target_weights))
            for index in range(final_start, len(target_weights)):
                target_weights[index] = final_answer_weight
        input_rows.append(prompt_ids + target_ids)
        label_rows.append([-100] * len(prompt_ids) + target_ids)
        weight_rows.append([0.0] * len(prompt_ids) + target_weights)

    pad_id = tokenizer.pad_token_id
    max_len = max(len(row) for row in input_rows)
    padded_inputs, padded_labels, padded_weights, attention_masks = [], [], [], []
    for input_ids, labels, weights in zip(input_rows, label_rows, weight_rows):
        pad_len = max_len - len(input_ids)
        padded_inputs.append(input_ids + [pad_id] * pad_len)
        padded_labels.append(labels + [-100] * pad_len)
        padded_weights.append(weights + [0.0] * pad_len)
        attention_masks.append([1] * len(input_ids) + [0] * pad_len)
    return {
        "input_ids": torch.tensor(padded_inputs, dtype=torch.long, device=device),
        "labels": torch.tensor(padded_labels, dtype=torch.long, device=device),
        "loss_weights": torch.tensor(padded_weights, dtype=torch.float32, device=device),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long, device=device),
    }


def weighted_token_nll(logits: torch.Tensor, labels: torch.Tensor, loss_weights: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = loss_weights[:, 1:].to(shift_logits.device, dtype=shift_logits.dtype)
    valid = shift_labels.ne(-100)
    shift_weights = shift_weights * valid
    per_token = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)
    return (per_token * shift_weights).sum() / shift_weights.sum().clamp_min(1.0)


def compute_sft_loss(
    model,
    tokenizer,
    items: Sequence[Any],
    max_prompt_len: int,
    max_total_len: int,
    final_answer_weight: float,
) -> torch.Tensor:
    batch = tokenize_supervised_batch(
        tokenizer=tokenizer,
        items=items,
        max_prompt_len=max_prompt_len,
        max_total_len=max_total_len,
        final_answer_weight=final_answer_weight,
        device=get_model_input_device(model),
    )
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    return weighted_token_nll(outputs.logits, batch["labels"], batch["loss_weights"])


@torch.no_grad()
def evaluate_generation(
    model,
    tokenizer,
    items: Sequence[Any],
    max_prompt_len: int,
    max_new_tokens: int,
    batch_size: int,
) -> Tuple[float, List[Dict[str, Any]]]:
    model.eval()
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    rows, correct = [], 0
    for batch_items in chunks(list(items), batch_size):
        prompts = [build_chat_prompt(item.question, tokenizer) for item in batch_items]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
            add_special_tokens=False,
        ).to(get_model_input_device(model))
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=get_generation_eos_ids(tokenizer),
        )
        prompt_len = encoded["input_ids"].shape[1]
        for index, item in enumerate(batch_items):
            raw_text = tokenizer.decode(generated[index][prompt_len:], skip_special_tokens=True)
            score = score_generation(raw_text, item.ground_truth)
            display_text = truncate_generation_for_display(score.text)
            prediction = score.prediction
            prediction_norm = score.prediction_norm
            target_norm = score.target_norm
            is_correct = score.correct
            correct += int(is_correct)
            rows.append(
                {
                    "id": item.qid,
                    "qid": item.qid,
                    "type": getattr(item, "type_name", ""),
                    "question": item.question,
                    "ground_truth": item.ground_truth,
                    "generation": display_text,
                    "raw_generation": raw_text,
                    "pred_answer_llama3_1": prediction,
                    "pred_answer_llama3_1_norm": prediction_norm,
                    "ground_truth_norm": target_norm,
                    "is_correct_llama3_1": is_correct,
                }
            )
    tokenizer.padding_side = old_padding_side
    return correct / max(len(items), 1), rows


def evaluate_repair_flat(model, tokenizer, items, max_prompt_len, max_new_tokens, batch_size):
    acc, rows = evaluate_generation(model, tokenizer, items, max_prompt_len, max_new_tokens, batch_size)
    no_final = sum(int(row["pred_answer_llama3_1_norm"] == "") for row in rows)
    return {
        "repair_generation_acc": acc,
        "repair_no_final_answer_rate": no_final / max(len(rows), 1),
        "repair_generation_total": len(items),
    }, rows


def evaluate_clean_accuracy(model, tokenizer, clean_items, max_prompt_len, max_new_tokens, batch_size):
    acc, rows = evaluate_generation(model, tokenizer, clean_items, max_prompt_len, max_new_tokens, batch_size)
    no_final = sum(int(row["pred_answer_llama3_1_norm"] == "") for row in rows)
    return {
        "clean_eval_acc": acc,
        "clean_eval_total": len(clean_items),
        "clean_no_final_answer_rate": no_final / max(len(rows), 1),
    }, rows


def save_generation_outputs(
    output_dir: str,
    output_stem: str,
    rows: Sequence[Dict[str, Any]],
    extra_summary: Optional[Dict[str, Any]] = None,
):
    """Save all/correct/wrong generations using the Llama evaluation contract."""
    all_rows = list(rows)
    clean_rows = [row for row in all_rows if row["is_correct_llama3_1"]]
    wrong_rows = [row for row in all_rows if not row["is_correct_llama3_1"]]
    all_path = os.path.join(output_dir, f"{output_stem}.json")
    clean_path = os.path.join(output_dir, f"{output_stem}_clean.json")
    wrong_path = os.path.join(output_dir, f"{output_stem}_wrong.json")
    summary_path = os.path.join(output_dir, f"{output_stem}_summary.json")
    write_json(all_path, all_rows)
    write_json(clean_path, clean_rows)
    write_json(wrong_path, wrong_rows)
    summary = {
        "num_total": len(all_rows),
        "num_correct": len(clean_rows),
        "num_wrong": len(wrong_rows),
        "greedy_accuracy": len(clean_rows) / max(len(all_rows), 1),
        "all_output_file": all_path,
        "clean_output_file": clean_path,
        "wrong_output_file": wrong_path,
        "do_sample": False,
    }
    if extra_summary:
        summary.update(extra_summary)
    write_json(summary_path, summary)
    return summary


def resolve_torch_dtype(name: str):
    if name == "auto":
        return "auto"
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def effective_soft_mask(logits: torch.Tensor, init_value: float, temperature: float) -> torch.Tensor:
    delta = (init_value - logits.float()) / max(temperature, 1e-6)
    close_raw = 2.0 * (torch.sigmoid(delta) - 0.5)
    close = close_raw.clamp(min=0.0, max=1.0)
    return 1.0 - close


def hard_mask_from_soft(mask_soft: torch.Tensor, hard_threshold: float, max_delete_ratio: float) -> torch.Tensor:
    """Match the hard SFT/RL scripts: 1 means keep, 0 means closed circuit."""
    candidate_close = mask_soft <= hard_threshold
    max_delete = int(mask_soft.numel() * max(0.0, min(1.0, max_delete_ratio)))
    if max_delete <= 0:
        return torch.ones_like(mask_soft)
    candidate_count = int(candidate_close.sum().item())
    if candidate_count <= max_delete:
        return (~candidate_close).to(mask_soft.dtype)
    flat = mask_soft.flatten()
    _, idx = torch.topk(-flat, k=max_delete)
    close_flat = torch.zeros_like(flat, dtype=torch.bool)
    close_flat[idx] = True
    close_flat = close_flat & candidate_close.flatten()
    return (~close_flat).view_as(mask_soft).to(mask_soft.dtype)


def infer_mask_value_type(path: str, tensor: torch.Tensor, configured: str) -> str:
    if configured != "auto":
        return configured
    lower_path = path.lower()
    x = tensor.detach().float()
    if "binary" in lower_path or tensor.dtype in {torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
        return "binary"
    if "probability" in lower_path or "prob_masks" in lower_path:
        return "probability"
    if x.numel() > 0:
        xmin = float(x.min().item())
        xmax = float(x.max().item())
        if xmin >= 0.0 and xmax <= 1.0:
            is_binary = bool(((x == 0.0) | (x == 1.0)).all().item())
            return "binary" if is_binary else "probability"
    return "logits"


def should_train_closed_circuit(path: str, args: SimpleNamespace, value_type: str) -> bool:
    if args.circuit_from == "closed":
        return True
    if args.circuit_from == "active":
        return False
    lower_path = path.lower()
    if value_type == "binary" and (
        "hard" in lower_path
        or "binary_masks" in lower_path
        or "sft" in lower_path
        or "rl" in lower_path
    ):
        return True
    if value_type == "logits" and "hard" in lower_path:
        return True
    return False


def tensor_to_active_indices(
    raw: torch.Tensor,
    path: str,
    args: SimpleNamespace,
    expected_rows: int,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    value_type = infer_mask_value_type(path, raw, args.mask_value_type)
    if value_type == "binary":
        keep = (raw.float() > 0.5).float()
    elif value_type == "probability":
        keep = raw.float().clamp(0.0, 1.0)
    elif value_type == "logits":
        keep = effective_soft_mask(raw, args.mask_init_value, args.mask_temperature)
    else:
        raise ValueError(f"Unsupported mask value type: {value_type}")
    keep = keep.flatten()
    if keep.numel() != expected_rows:
        raise ValueError(f"mask has {keep.numel()} values, expected {expected_rows}.")

    train_closed = should_train_closed_circuit(path, args, value_type)
    if value_type == "binary":
        hard_keep = keep
    else:
        hard_keep = hard_mask_from_soft(keep, args.hard_threshold, args.max_delete_ratio)

    if train_closed:
        active = hard_keep <= args.mask_threshold
    else:
        active = hard_keep > args.mask_threshold
    indices = active.nonzero(as_tuple=False).flatten().long()
    report = {
        "value_type": value_type,
        "train_closed_circuit": bool(train_closed),
        "mask_values": int(keep.numel()),
        "active_rows": int(indices.numel()),
        "active_ratio": float(indices.numel() / max(keep.numel(), 1)),
        "hard_threshold": float(args.hard_threshold),
        "max_delete_ratio": float(args.max_delete_ratio),
        "hard_keep_rows": int((hard_keep > args.mask_threshold).sum().item()),
        "hard_closed_rows": int((hard_keep <= args.mask_threshold).sum().item()),
        "keep_min": float(keep.min().item()) if keep.numel() else 0.0,
        "keep_max": float(keep.max().item()) if keep.numel() else 0.0,
        "keep_mean": float(keep.mean().item()) if keep.numel() else 0.0,
    }
    return indices, report


def get_parent_and_attr(model: nn.Module, module_name: str):
    parent_name, attr_name = module_name.rsplit(".", 1) if "." in module_name else ("", module_name)
    parent = model.get_submodule(parent_name) if parent_name else model
    return parent, attr_name


def wrap_linear_rows(model: nn.Module, module_name: str, indices: torch.Tensor) -> Dict[str, Any]:
    parent, attr_name = get_parent_and_attr(model, module_name)
    module = getattr(parent, attr_name)
    if not isinstance(module, nn.Linear):
        raise TypeError(f"{module_name} is not nn.Linear: {type(module)}")
    wrapped = RowSubsetLinear(module, indices)
    setattr(parent, attr_name, wrapped)
    return {
        "module": module_name,
        "kind": "linear_rows",
        "active_rows": int(indices.numel()),
        "out_features": int(module.out_features),
        "in_features": int(module.in_features),
        "trainable_params": int(indices.numel() * module.in_features + (indices.numel() if module.bias is not None else 0)),
    }


def sorted_attention_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    modules = [(name, module) for name, module in model.named_modules() if name.endswith("self_attn")]

    def layer_index(item):
        match = re.search(r"\.layers\.(\d+)\.self_attn$", item[0])
        return int(match.group(1)) if match else 10**9

    return sorted(modules, key=layer_index)


def apply_pt_mask(model: nn.Module, args: SimpleNamespace) -> Tuple[List[Dict[str, Any]], List[nn.Parameter]]:
    state = torch.load(args.mask_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"Expected mask state dict in {args.mask_path}, got {type(state)}.")

    target_suffixes = tuple(part.strip() for part in args.target_modules.split(",") if part.strip())
    expected = {name for name, m in model.named_modules()
                if isinstance(m, nn.Linear) and name.endswith(target_suffixes)}
    if not expected or not expected.issubset(state):
        raise ValueError("Mask is missing MLP layers for the selected model")
    wrapped_reports: List[Dict[str, Any]] = []

    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not name.endswith(target_suffixes):
            continue
        if name not in state:
            continue
        indices, mask_report = tensor_to_active_indices(state[name], args.mask_path, args, module.out_features)
        if indices.numel() == 0:
            print(f"[Mask] skip {name}: no active rows after threshold.")
            continue
        report = wrap_linear_rows(model, name, indices)
        report.update(mask_report)
        wrapped_reports.append(report)
        print(f"[RESCUE] wrapped {name}: active_rows={indices.numel()}/{module.out_features}")

    if args.patch_attention:
        num_kv_heads = int(
            getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
        )
        num_heads = int(model.config.num_attention_heads)
        if num_kv_heads != num_heads:
            raise ValueError(
                "PATCH_ATTENTION=True is disabled for Llama GQA: "
                f"num_attention_heads={num_heads}, num_key_value_heads={num_kv_heads}. "
                "Use MLP circuit tuning unless a dedicated GQA head mapping is implemented."
            )
        for attn_name, attn_module in sorted_attention_modules(model):
            if attn_name not in state:
                continue
            raw = state[attn_name]
            head_indices, mask_report = tensor_to_active_indices(raw, args.mask_path, args, num_heads)
            if head_indices.numel() == 0:
                print(f"[Mask] skip {attn_name}: no active heads after threshold.")
                continue
            if not hasattr(attn_module, "o_proj") or not isinstance(attn_module.o_proj, nn.Linear):
                print(f"[Mask] skip {attn_name}: no Linear o_proj.")
                continue
            o_proj = attn_module.o_proj
            if o_proj.out_features % num_heads != 0:
                print(f"[Mask] skip {attn_name}: o_proj.out_features not divisible by heads.")
                continue
            head_dim = o_proj.out_features // num_heads
            row_indices = torch.cat([
                torch.arange(int(h) * head_dim, (int(h) + 1) * head_dim)
                for h in head_indices.cpu().tolist()
            ])
            report = wrap_linear_rows(model, f"{attn_name}.o_proj", row_indices)
            report.update(mask_report)
            report.update({"kind": "attention_o_proj_rows", "active_heads": int(head_indices.numel()), "head_dim": int(head_dim)})
            wrapped_reports.append(report)
            print(
                f"[RESCUE] wrapped {attn_name}.o_proj: "
                f"active_heads={head_indices.numel()}/{num_heads}, rows={row_indices.numel()}"
            )

    trainable = [p for p in model.parameters() if p.requires_grad]
    return wrapped_reports, trainable


def load_json_flat_mask(mask_path: str, min_frequency: int) -> List[int]:
    paths = []
    if os.path.isdir(mask_path):
        paths = sorted(
            os.path.join(mask_path, name)
            for name in os.listdir(mask_path)
            if name.endswith(".json")
        )
    else:
        paths = [mask_path]
    if not paths:
        raise ValueError(f"No JSON mask files found in {mask_path}")

    counts: Dict[int, int] = {}
    flat_len = None
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dist = data.get("mask_distribution", data)
        flat = dist.get("flat_mask")
        if flat is not None:
            flat_len = len(flat)
            active = [i for i, value in enumerate(flat) if float(value) > 0.0]
        else:
            active = [int(i) for i in dist.get("active_flat_indices", data.get("active_flat_indices", []))]
        for index in active:
            counts[int(index)] = counts.get(int(index), 0) + 1
    selected = sorted(index for index, count in counts.items() if count >= min_frequency)
    print(f"[JSON Mask] files={len(paths)}, flat_len={flat_len}, selected_indices={len(selected)}")
    return selected


def apply_json_attention_mask(model: nn.Module, args: SimpleNamespace) -> Tuple[List[Dict[str, Any]], List[nn.Parameter]]:
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
    )
    if num_kv_heads != int(model.config.num_attention_heads):
        raise ValueError(
            "JSON attention circuit tuning is not enabled for Llama GQA because "
            "query-head and key/value-head counts differ."
        )
    active_flat = load_json_flat_mask(args.mask_path, args.json_min_frequency)
    attn_modules = sorted_attention_modules(model)
    num_layers = len(attn_modules)
    num_heads = int(model.config.num_attention_heads)
    expected = num_layers * num_heads
    if any(index < 0 or index >= expected for index in active_flat):
        raise ValueError(
            f"JSON flat attention mask does not match this model: "
            f"max_index={max(active_flat) if active_flat else -1}, expected_total={expected}."
        )

    by_layer: Dict[int, List[int]] = {}
    for flat_index in active_flat:
        layer = flat_index // num_heads
        head = flat_index % num_heads
        by_layer.setdefault(layer, []).append(head)

    wrapped_reports: List[Dict[str, Any]] = []
    for layer, heads in sorted(by_layer.items()):
        attn_name, attn_module = attn_modules[layer]
        if not hasattr(attn_module, "o_proj") or not isinstance(attn_module.o_proj, nn.Linear):
            continue
        o_proj = attn_module.o_proj
        if o_proj.out_features % num_heads != 0:
            continue
        head_dim = o_proj.out_features // num_heads
        row_indices = torch.cat([
            torch.arange(int(h) * head_dim, (int(h) + 1) * head_dim)
            for h in sorted(set(heads))
        ])
        report = wrap_linear_rows(model, f"{attn_name}.o_proj", row_indices)
        report.update({
            "kind": "json_attention_o_proj_rows",
            "active_heads": len(set(heads)),
            "head_dim": int(head_dim),
            "mask_values": expected,
            "active_ratio": len(active_flat) / max(expected, 1),
        })
        wrapped_reports.append(report)
        print(f"[RESCUE] wrapped {attn_name}.o_proj from JSON: heads={len(set(heads))}/{num_heads}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    return wrapped_reports, trainable


def apply_circuit_tuners(model: nn.Module, args: SimpleNamespace) -> Tuple[List[Dict[str, Any]], List[nn.Parameter]]:
    for param in model.parameters():
        param.requires_grad = False
    lower = args.mask_path.lower()
    if os.path.isdir(args.mask_path) or lower.endswith(".json"):
        return apply_json_attention_mask(model, args)
    return apply_pt_mask(model, args)


def merge_row_subset_modules(model: nn.Module) -> int:
    merged = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, RowSubsetLinear):
            continue
        parent, attr_name = get_parent_and_attr(model, name)
        setattr(parent, attr_name, module.merge())
        merged += 1
    return merged


def summarize_trainable_parameters(trainable_params: Sequence[nn.Parameter], model: nn.Module) -> Dict[str, Any]:
    trainable = sum(p.numel() for p in trainable_params)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_ratio": float(trainable / max(total, 1)),
    }


def capture_delta_state(model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, RowSubsetLinear):
            row = {
                "active_indices": module.active_indices.detach().cpu(),
                "delta_weight": module.delta_weight.detach().cpu().clone(),
            }
            if module.delta_bias is not None:
                row["delta_bias"] = module.delta_bias.detach().cpu().clone()
            state[name] = row
    return state


def restore_delta_state(model: nn.Module, state: Dict[str, Dict[str, torch.Tensor]]):
    restored = 0
    for name, module in model.named_modules():
        if not isinstance(module, RowSubsetLinear) or name not in state:
            continue
        row = state[name]
        module.delta_weight.data.copy_(row["delta_weight"].to(module.delta_weight.device))
        if module.delta_bias is not None and "delta_bias" in row:
            module.delta_bias.data.copy_(row["delta_bias"].to(module.delta_bias.device))
        restored += 1
    print(f"[Best] restored delta state for {restored} modules")


def save_merged_full_model(model, tokenizer, output_dir: str):
    ensure_dir(output_dir)
    merged = merge_row_subset_modules(model)
    model.config.use_cache = True
    print(f"[Save] merged {merged} RowSubsetLinear modules into full model: {output_dir}")
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)


def main():
    args = build_config()
    ensure_dir(args.output_dir)
    set_random_seed(args.seed)

    print("=" * 100)
    print("RESCUE circuit-only supervised repair")
    print("=" * 100)
    print(f"MODEL_PATH       = {args.model_path}")
    print(f"MASK_PATH        = {args.mask_path}")
    print(f"OUTPUT_DIR       = {args.output_dir}")
    print(f"REPAIR_DATA_PATH = {args.repair_data_path}")
    print(f"CLEAN_DATA_PATH  = {args.clean_data_path}")
    print(f"REPAIR_SPLIT     = train {args.train_repair_samples}, eval {args.eval_repair_samples}")
    print(f"RESCUE           = epochs={args.num_epochs}, lr={args.lr}, circuit_from={args.circuit_from}")
    print(f"FINAL_ANS_WEIGHT = {args.final_answer_weight}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=resolve_torch_dtype(args.torch_dtype),
        device_map="auto",
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    model.config.use_cache = False

    wrapped_reports, trainable_params = apply_circuit_tuners(model, args)
    if not trainable_params:
        raise RuntimeError("No trainable circuit parameters were created. Check mask path, mask polarity, and target modules.")

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    param_summary = summarize_trainable_parameters(trainable_params, model)
    print(
        f"[Trainable] {param_summary['trainable_params']:,}/"
        f"{param_summary['total_params']:,} ({param_summary['trainable_ratio'] * 100:.6f}%)"
    )
    write_json(
        os.path.join(args.output_dir, "run_config.json"),
        {
            **vars(args),
            **param_summary,
            "wrapped_modules": wrapped_reports,
        },
    )

    repair_rows = load_json_auto(args.repair_data_path)
    train_repair_items, eval_repair_items = build_flat_repair_splits(
        repair_rows,
        args.train_repair_samples,
        args.eval_repair_samples,
    )
    clean_rows = load_json_auto(args.clean_data_path)
    clean_items = build_clean_items(clean_rows)
    train_clean_items = clean_items[:args.train_clean_samples]
    eval_clean_items = clean_items[args.train_clean_samples:args.train_clean_samples + args.eval_clean_samples]
    if len(eval_clean_items) != args.eval_clean_samples:
        raise ValueError("Insufficient clean data for the configured evaluation split")
    effective_clean_weight = args.clean_nll_weight if args.clean_protection else 0.0
    if effective_clean_weight > 0 and not train_clean_items:
        raise ValueError("--clean-protection is enabled but no clean training items were built.")
    print(f"[Data] repair train={len(train_repair_items)}, repair eval={len(eval_repair_items)}")
    print(f"[Data] clean train={len(train_clean_items)}, clean eval={len(eval_clean_items)}")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    step_log_path = os.path.join(args.output_dir, "train_step_logs.jsonl")
    epoch_log_path = os.path.join(args.output_dir, "epoch_metrics.jsonl")
    best_score = (-math.inf, -math.inf)
    best_delta_state: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
    best_epoch = -1

    print("\n[Init Evaluation] base model + zero circuit deltas")
    init_repair_metrics, init_repair_generations = evaluate_repair_flat(
        model, tokenizer, eval_repair_items, args.max_prompt_len, args.max_new_tokens, args.eval_batch_size
    )
    init_clean_metrics, init_clean_generations = evaluate_clean_accuracy(
        model, tokenizer, eval_clean_items, args.max_prompt_len, args.max_new_tokens, args.eval_batch_size
    )
    init_row = {
        "epoch": 0,
        **init_repair_metrics,
        **init_clean_metrics,
        "clean_acc_drop_from_init": 0.0,
        "best_saved": False,
    }
    write_json(os.path.join(args.output_dir, "init_eval_metrics.json"), init_row)
    save_generation_outputs(
        args.output_dir,
        "init_repair_generations",
        init_repair_generations,
        {"split": "repair_eval", "epoch": 0},
    )
    save_generation_outputs(
        args.output_dir,
        "init_clean_generations",
        init_clean_generations,
        {"split": "clean_eval", "epoch": 0},
    )
    append_jsonl(epoch_log_path, init_row)
    base_clean_acc = init_clean_metrics["clean_eval_acc"]
    print(f"  repair_acc={init_repair_metrics['repair_generation_acc']:.6f}, clean_acc={base_clean_acc:.6f}")

    global_step = 0
    clean_cursor = 0
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        repair_batches = make_repair_batches(train_repair_items, args.train_micro_batch_size)
        epoch_losses, epoch_repair_losses, epoch_clean_losses = [], [], []
        print(f"\n[Epoch {epoch}/{args.num_epochs}] repair batches={len(repair_batches)}")

        for step_index, repair_batch in enumerate(repair_batches):
            global_step += 1
            optimizer.zero_grad(set_to_none=True)
            repair_loss = compute_sft_loss(
                model,
                tokenizer,
                repair_batch,
                args.max_prompt_len,
                args.max_total_len,
                args.final_answer_weight,
            )
            repair_loss.backward()

            clean_loss_value = 0.0
            if effective_clean_weight > 0:
                clean_batch = []
                for _ in range(len(repair_batch)):
                    clean_batch.append(train_clean_items[clean_cursor % len(train_clean_items)])
                    clean_cursor += 1
                clean_loss = compute_sft_loss(
                    model,
                    tokenizer,
                    clean_batch,
                    args.max_prompt_len,
                    args.max_total_len,
                    args.final_answer_weight,
                )
                (effective_clean_weight * clean_loss).backward()
                clean_loss_value = float(clean_loss.detach().item())

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            repair_loss_value = float(repair_loss.detach().item())
            total_loss_value = repair_loss_value + effective_clean_weight * clean_loss_value
            epoch_repair_losses.append(repair_loss_value)
            epoch_clean_losses.append(clean_loss_value)
            epoch_losses.append(total_loss_value)
            append_jsonl(
                step_log_path,
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "repair_batch_index": step_index,
                    "repair_loss": repair_loss_value,
                    "clean_nll": clean_loss_value,
                    "clean_protection": args.clean_protection,
                    "clean_nll_weight": effective_clean_weight,
                    "total_loss": total_loss_value,
                    "num_repair_items": len(repair_batch),
                },
            )
            if step_index == 0 or (step_index + 1) == len(repair_batches):
                print(
                    f"  step {step_index + 1}/{len(repair_batches)}: "
                    f"repair_loss={repair_loss_value:.6f}, clean_nll={clean_loss_value:.6f}"
                )

        repair_metrics, repair_generations = evaluate_repair_flat(
            model, tokenizer, eval_repair_items, args.max_prompt_len, args.max_new_tokens, args.eval_batch_size
        )
        clean_metrics, clean_generations = evaluate_clean_accuracy(
            model, tokenizer, eval_clean_items, args.max_prompt_len, args.max_new_tokens, args.eval_batch_size
        )
        train_repair_metrics = {}
        if args.eval_train_repair:
            train_metrics, train_generations = evaluate_repair_flat(
                model, tokenizer, train_repair_items, args.max_prompt_len, args.max_new_tokens, args.eval_batch_size
            )
            train_repair_metrics = {f"train_{key}": value for key, value in train_metrics.items()}
            save_generation_outputs(
                args.output_dir,
                f"epoch_{epoch:02d}_train_repair_generations",
                train_generations,
                {"split": "repair_train", "epoch": epoch},
            )

        if args.save_epoch_deltas:
            torch.save(capture_delta_state(model), os.path.join(args.output_dir, f"epoch_{epoch:02d}_deltas.pt"))

        current_score = (repair_metrics["repair_generation_acc"], clean_metrics["clean_eval_acc"])
        best_saved = False
        if current_score > best_score:
            best_score = current_score
            best_saved = True
            best_epoch = epoch
            best_delta_state = capture_delta_state(model)
            torch.save(best_delta_state, os.path.join(args.output_dir, "best_deltas.pt"))
            write_json(
                os.path.join(args.output_dir, "best_delta_metrics.json"),
                {
                    "epoch": epoch,
                    "repair_generation_acc": current_score[0],
                    "clean_eval_acc": current_score[1],
                },
            )

        epoch_row = {
            "epoch": epoch,
            "train_total_loss": float(np.mean(epoch_losses)),
            "train_repair_loss": float(np.mean(epoch_repair_losses)),
            "train_clean_nll": float(np.mean(epoch_clean_losses)),
            "clean_protection": args.clean_protection,
            "clean_nll_weight": effective_clean_weight,
            **repair_metrics,
            **clean_metrics,
            **train_repair_metrics,
            "clean_acc_drop_from_init": base_clean_acc - clean_metrics["clean_eval_acc"],
            "best_saved": best_saved,
            "best_epoch": best_epoch,
        }
        append_jsonl(epoch_log_path, epoch_row)
        save_generation_outputs(
            args.output_dir,
            f"epoch_{epoch:02d}_repair_generations",
            repair_generations,
            {"split": "repair_eval", "epoch": epoch},
        )
        save_generation_outputs(
            args.output_dir,
            f"epoch_{epoch:02d}_clean_generations",
            clean_generations,
            {"split": "clean_eval", "epoch": epoch},
        )
        write_json(os.path.join(args.output_dir, "latest_metrics.json"), epoch_row)
        print(
            f"[Epoch {epoch}] repair_acc={repair_metrics['repair_generation_acc']:.6f}, "
            f"clean_acc={clean_metrics['clean_eval_acc']:.6f}, "
            f"clean_drop={epoch_row['clean_acc_drop_from_init']:.6f}, "
            f"best_seen={best_saved}"
        )

    final_dir = os.path.join(args.output_dir, "final_model")
    if best_delta_state is not None:
        restore_delta_state(model, best_delta_state)
    final_repair_metrics, final_repair_generations = evaluate_repair_flat(
        model,
        tokenizer,
        eval_repair_items,
        args.max_prompt_len,
        args.max_new_tokens,
        args.eval_batch_size,
    )
    final_clean_metrics, final_clean_generations = evaluate_clean_accuracy(
        model,
        tokenizer,
        eval_clean_items,
        args.max_prompt_len,
        args.max_new_tokens,
        args.eval_batch_size,
    )
    save_generation_outputs(
        args.output_dir,
        "final_repair_generations",
        final_repair_generations,
        {"split": "repair_eval", "best_epoch": best_epoch},
    )
    save_generation_outputs(
        args.output_dir,
        "final_clean_generations",
        final_clean_generations,
        {"split": "clean_eval", "best_epoch": best_epoch},
    )
    save_merged_full_model(model, tokenizer, final_dir)
    write_json(
        os.path.join(args.output_dir, "final_summary.json"),
        {
            "final_model": final_dir,
            "best_epoch": best_epoch,
            "best_score_seen": {
                "repair_generation_acc": best_score[0],
                "clean_eval_acc": best_score[1],
            },
            "final_best_repair_metrics": final_repair_metrics,
            "final_best_clean_metrics": final_clean_metrics,
            **param_summary,
        },
    )
    print("=" * 100)
    print("Finished RESCUE circuit-only repair.")
    print(f"Metrics    : {epoch_log_path}")
    print(f"Final model: {final_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
