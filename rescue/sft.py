"""Stage 1: learn a binary MLP mask with supervised GSM8K traces."""

import os
import csv
import json
import random
import re
from typing import Dict, List, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

# ============================================================
# Utils
# ============================================================

def set_random_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_json_auto(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "results" in data and isinstance(data["results"], list):
        return data["results"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported json format: {path}")


def safe_get(item: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in item and item[k] is not None:
            return item[k]
    return default


def normalize_text(x: Optional[str]) -> str:
    if x is None:
        return ""
    return str(x).strip()


_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def normalize_numeric_string(s: Any) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    if not s:
        return ""

    m = _NUMBER_RE.search(s)
    if not m:
        return s.lower().strip()

    val = m.group(0).replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        f = float(val)
        if abs(f - round(f)) < 1e-9:
            return str(int(round(f)))
        return ("%.10f" % f).rstrip("0").rstrip(".")
    except Exception:
        return val


def _last_number(text: str) -> str:
    nums = _NUMBER_RE.findall(text or "")
    return normalize_numeric_string(nums[-1]) if nums else ""


def extract_ground_truth(item: Dict[str, Any]) -> str:
    """Read a numeric label without taking an intermediate GSM8K number."""
    explicit = normalize_text(safe_get(item, ["ground_truth", "label"]))
    if explicit:
        marked = re.findall(r"####\s*([^\n\r]+)", explicit)
        return _last_number(marked[-1] if marked else explicit) or explicit

    raw_answer = normalize_text(safe_get(item, ["answer", "raw_answer"]))
    marked = re.findall(r"####\s*([^\n\r]+)", raw_answer)
    if marked:
        return _last_number(marked[-1])
    final_matches = list(
        re.finditer(
            r"Final\s+[Aa]nswer\s*[:：]\s*([^\n\r]+)",
            raw_answer,
            flags=re.IGNORECASE,
        )
    )
    if final_matches:
        return _last_number(final_matches[-1].group(1))
    return _last_number(raw_answer)


def parse_final_answer_strict(text: str) -> str:
    """Extract answer only from explicit Final Answer / GSM8K #### markers.

    Do not fallback to the last number in the whole generation; otherwise
    incomplete generations like "... first 4 hours" get wrongly parsed as 4.
    """
    text = (text or "").strip()
    if not text:
        return ""

    matches = list(re.finditer(r"Final\s+[Aa]nswer\s*[:：]\s*([^\n\r]+)", text, flags=re.IGNORECASE))
    if matches:
        ans_line = matches[-1].group(1).strip()
        ans_num = _last_number(ans_line)
        return ans_num if ans_num else ans_line

    matches = list(re.finditer(r"####\s*([^\n\r]+)", text))
    if matches:
        ans_line = matches[-1].group(1).strip()
        ans_num = _last_number(ans_line)
        return ans_num if ans_num else ans_line

    return ""


def parse_final_answer_flexible(text: str) -> str:
    """Prefer an explicit answer marker, then tolerate Llama format drift."""
    text = clean_generation_for_scoring(text)
    return parse_final_answer_strict(text) or _last_number(text)


def clean_generation_for_scoring(text: str) -> str:
    if text is None:
        return ""
    s = str(text)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"</?think>", "", s, flags=re.IGNORECASE)
    for tok in [
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
    ]:
        s = s.replace(tok, "")

    # Do NOT stop at "\n###". Llama sometimes uses ### Step 1 / ### Final Answer.
    stop_markers = [
        "\nQuestion:", "\nHuman:", "\nComment:",
        "\nInstruction:", "\nUser:", "\nAssistant:", "\n[INST]",
    ]
    cut_pos = len(s)
    for marker in stop_markers:
        pos = s.find(marker)
        if pos != -1:
            cut_pos = min(cut_pos, pos)
    return s[:cut_pos].strip()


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


def disable_generation_max_length_warning(model):
    """Clear model.generation_config.max_length so max_new_tokens alone controls generation."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and hasattr(gen_cfg, "max_length"):
        gen_cfg.max_length = None
    return model


# ============================================================
# RESCUE-style Mask Wrappers
#   - hard binary forward
#   - soft gradient backward (STE)
# ============================================================

class AblatedLinear(nn.Module):
    enabled = True
    mask_mode = "ste"  # soft | ste | hard
    mask_temperature = 1.0
    mask_init_value = 0.2
    hard_threshold = 0.5
    max_delete_ratio = 1.0
    sensitivity_probe_offset = 0.0

    def __init__(self, original_layer: nn.Linear, init_value: float = 0.2):
        super().__init__()
        self.original_layer = original_layer
        for p in self.original_layer.parameters():
            p.requires_grad = False

        out_features = original_layer.out_features
        device = original_layer.weight.device
        self.init_value = init_value

        # logits in float32 for stability
        self.logits = nn.Parameter(
            torch.ones(out_features, device=device, dtype=torch.float32) * init_value
        )

    def get_mask(self, hard: Optional[bool] = None):
        mask_soft = effective_mask_prob(self.logits)
        mode = self.mask_mode if hard is None else ("ste" if hard else "soft")
        if mode == "soft":
            return mask_soft.to(self.original_layer.weight.dtype)
        if mode == "hard":
            return hard_mask_from_soft(mask_soft, self.hard_threshold, self.max_delete_ratio).to(self.original_layer.weight.dtype)
        if mode != "ste":
            raise ValueError(f"Unsupported mask mode: {mode}")

        mask_hard = hard_mask_from_soft(mask_soft, self.hard_threshold, self.max_delete_ratio).to(mask_soft.dtype)
        mask = mask_hard - mask_soft.detach() + mask_soft
        return mask.to(self.original_layer.weight.dtype)

    def forward(self, x):
        out = self.original_layer(x)
        if not AblatedLinear.enabled:
            return out
        mask = self.get_mask()
        return out * mask

    @staticmethod
    def save_masks(model):
        state = {}
        for name, module in model.named_modules():
            if isinstance(module, AblatedLinear):
                state[name] = module.logits.detach().cpu()
        return state

    @staticmethod
    def load_masks(model, state):
        count = 0
        for name, module in model.named_modules():
            if isinstance(module, AblatedLinear) and name in state:
                module.logits.data.copy_(state[name].to(module.logits.device))
                count += 1
        return count


class MaskedAttentionWrapper(nn.Module):
    enabled = True
    mask_mode = "ste"  # soft | ste | hard
    mask_temperature = 1.0
    mask_init_value = 0.2
    hard_threshold = 0.5
    max_delete_ratio = 1.0
    sensitivity_probe_offset = 0.0

    def __init__(self, original_attn: nn.Module, num_attention_heads: int, init_value: float = 0.2):
        super().__init__()
        self.original_attn = original_attn
        self.num_attention_heads = num_attention_heads

        for p in self.original_attn.parameters():
            p.requires_grad = False

        device = next(self.original_attn.parameters()).device
        self.init_value = init_value
        self.logits = nn.Parameter(
            torch.ones(num_attention_heads, device=device, dtype=torch.float32) * init_value
        )

    def get_mask(self, hard: Optional[bool] = None):
        mask_soft = effective_mask_prob(self.logits)
        mode = self.mask_mode if hard is None else ("ste" if hard else "soft")
        if mode == "soft":
            return mask_soft
        if mode == "hard":
            return hard_mask_from_soft(mask_soft, self.hard_threshold, self.max_delete_ratio).to(mask_soft.dtype)
        if mode != "ste":
            raise ValueError(f"Unsupported mask mode: {mode}")

        mask_hard = hard_mask_from_soft(mask_soft, self.hard_threshold, self.max_delete_ratio).to(mask_soft.dtype)
        mask = mask_hard - mask_soft.detach() + mask_soft
        return mask

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        **kwargs
    ):
        outputs = self.original_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs
        )

        if not MaskedAttentionWrapper.enabled:
            return outputs

        attn_output = outputs[0]
        head_mask = self.get_mask().to(attn_output.dtype)

        hidden_dim = attn_output.shape[-1]
        assert hidden_dim % self.num_attention_heads == 0, \
            "attention hidden dim must be divisible by num_attention_heads"

        head_dim = hidden_dim // self.num_attention_heads
        expanded_mask = head_mask.repeat_interleave(head_dim)

        while expanded_mask.dim() < attn_output.dim():
            expanded_mask = expanded_mask.unsqueeze(0)

        masked_output = attn_output * expanded_mask
        return (masked_output,) + outputs[1:]

    @staticmethod
    def save_masks(model):
        state = {}
        for name, module in model.named_modules():
            if isinstance(module, MaskedAttentionWrapper):
                state[name] = module.logits.detach().cpu()
        return state

    @staticmethod
    def load_masks(model, state):
        count = 0
        for name, module in model.named_modules():
            if isinstance(module, MaskedAttentionWrapper) and name in state:
                module.logits.data.copy_(state[name].to(module.logits.device))
                count += 1
        return count


def save_all_masks(model, path: str):
    state = {}
    state.update(MaskedAttentionWrapper.save_masks(model))
    state.update(AblatedLinear.save_masks(model))
    torch.save(state, path)
    print(f"[Save] masks -> {path}")


def hard_mask_from_soft(mask_soft: torch.Tensor, hard_threshold: float, max_delete_ratio: float) -> torch.Tensor:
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


def save_binary_masks(model, path: str):
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, MaskedAttentionWrapper):
            mask = effective_mask_prob(module.logits.detach())
            state[name] = hard_mask_from_soft(mask, MaskedAttentionWrapper.hard_threshold, MaskedAttentionWrapper.max_delete_ratio).to(torch.uint8).cpu()
        elif isinstance(module, AblatedLinear):
            mask = effective_mask_prob(module.logits.detach())
            state[name] = hard_mask_from_soft(mask, AblatedLinear.hard_threshold, AblatedLinear.max_delete_ratio).to(torch.uint8).cpu()
    torch.save(state, path)
    print(f"[Save] binary masks -> {path}")


def set_mask_mode(mode: str, temperature: float = 1.0, init_value: float = 0.2, hard_threshold: float = 0.5, max_delete_ratio: float = 1.0):
    if mode not in {"soft", "ste", "hard"}:
        raise ValueError("MASK_MODE must be one of: soft, ste, hard")
    if temperature <= 0:
        raise ValueError("MASK_TEMPERATURE must be > 0")
    if not 0.0 < hard_threshold < 1.0:
        raise ValueError("HARD_THRESHOLD must be in (0, 1)")
    if not 0.0 <= max_delete_ratio <= 1.0:
        raise ValueError("MAX_DELETE_RATIO must be in [0, 1]")
    AblatedLinear.mask_mode = mode
    MaskedAttentionWrapper.mask_mode = mode
    AblatedLinear.mask_temperature = temperature
    MaskedAttentionWrapper.mask_temperature = temperature
    AblatedLinear.mask_init_value = init_value
    MaskedAttentionWrapper.mask_init_value = init_value
    AblatedLinear.hard_threshold = hard_threshold
    MaskedAttentionWrapper.hard_threshold = hard_threshold
    AblatedLinear.max_delete_ratio = max_delete_ratio
    MaskedAttentionWrapper.max_delete_ratio = max_delete_ratio


def set_mask_probe_offset(offset: float):
    AblatedLinear.sensitivity_probe_offset = offset
    MaskedAttentionWrapper.sensitivity_probe_offset = offset


def effective_mask_prob(logits: torch.Tensor) -> torch.Tensor:
    """
    Identity-centered soft closure.

    At logits == init_value, forward mask is exactly 1.0. Decreasing logits
    produces a continuous closure in [0, 1], so mask moves from 1 toward 0.
    The straight-through clamp keeps useful gradients at the initial boundary
    without applying a diffuse 0.98-style attenuation to every neuron.
    """
    delta = (
        AblatedLinear.mask_init_value
        - logits
        + AblatedLinear.sensitivity_probe_offset
    ) / max(AblatedLinear.mask_temperature, 1e-6)
    close_raw = 2.0 * (torch.sigmoid(delta) - 0.5)
    close_forward = close_raw.clamp(min=0.0, max=1.0)
    close = close_forward.detach() - close_raw.detach() + close_raw
    return 1.0 - close


# ============================================================
# Patch model
# ============================================================

def patch_model(model, patch_attention: bool = True):
    """
    Patch:
      - self_attn -> MaskedAttentionWrapper
      - gate_proj / up_proj / down_proj -> AblatedLinear
    """
    mlp_targets = ["gate_proj", "up_proj", "down_proj"]

    num_attention_heads = model.config.num_attention_heads
    print(f"[Patch] num_attention_heads = {num_attention_heads}")
    num_key_value_heads = getattr(
        model.config,
        "num_key_value_heads",
        num_attention_heads,
    )
    if patch_attention and num_key_value_heads != num_attention_heads:
        raise ValueError(
            "Llama 3.1 uses grouped-query attention "
            f"({num_attention_heads} query heads, {num_key_value_heads} KV heads). "
            "This pipeline intentionally supports MLP masks only; keep "
            "PATCH_ATTENTION=False."
        )

    attn_params = []
    mlp_params = []

    if patch_attention:
        for name, module in list(model.named_modules()):
            if name.endswith("self_attn"):
                parent_name = ".".join(name.split(".")[:-1])
                parent = model.get_submodule(parent_name)
                wrapped = MaskedAttentionWrapper(module, num_attention_heads=num_attention_heads, init_value=0.2)
                setattr(parent, "self_attn", wrapped)
                attn_params.append(wrapped.logits)

    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            for target in mlp_targets:
                if name.endswith(target):
                    parent_name = ".".join(name.split(".")[:-1])
                    attr_name = name.split(".")[-1]
                    parent = model.get_submodule(parent_name)
                    wrapped = AblatedLinear(module, init_value=0.2)
                    setattr(parent, attr_name, wrapped)
                    mlp_params.append(wrapped.logits)
                    break

    print(f"[Patch] patched {len(attn_params)} attention wrappers")
    print(f"[Patch] patched {len(mlp_params)} mlp wrappers")
    expected_mlp_wrappers = int(model.config.num_hidden_layers) * len(mlp_targets)
    if len(mlp_params) != expected_mlp_wrappers:
        raise RuntimeError(
            "Unexpected Llama MLP patch count: "
            f"{len(mlp_params)} != {expected_mlp_wrappers}. "
            "Check the Transformers model implementation."
        )
    return attn_params + mlp_params, attn_params, mlp_params


# ============================================================
# Prompt / Target
# ============================================================

def build_prompt(question: str, tokenizer) -> str:
    """Llama 3.1 Instruct chat prompt.

    Keep instructions in the system message and the actual problem only in the
    user message. The old version duplicated the question in both places, which
    makes the prompt longer and can worsen Llama-style verbosity.
    """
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

def build_target(corrected_reasoning: str, ground_truth: Optional[str] = None) -> str:
    text = corrected_reasoning.strip()
    text = re.sub(r"^\s*Reasoning\s*:\s*", "", text, flags=re.IGNORECASE)
    target = "Reasoning: " + text if not text.startswith("Reasoning:") else text
    gt = normalize_text(ground_truth)

    # Standardize a raw GSM8K target to the same Llama response contract.
    gsm_markers = re.findall(r"####\s*([^\n\r]+)", target)
    if gsm_markers:
        marker_answer = _last_number(gsm_markers[-1])
        target = re.sub(
            r"\n?\s*####\s*[^\n\r]+",
            "",
            target,
        ).rstrip()
        final_answer = gt or marker_answer
        if final_answer:
            target += f"\nFinal Answer: {final_answer}"

    # The prompt and evaluator require an explicit final-answer line. Some
    # repair datasets only store the corrected reasoning steps and keep the
    # answer in ground_truth/answer, which otherwise teaches no-final outputs.
    if parse_final_answer_strict(target) == "":
        if gt:
            target = target.rstrip() + f"\nFinal Answer: {gt}"
    return target


# ============================================================
# Dataset
# ============================================================

class RESCUERepairDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length: int = 512):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        for i, item in enumerate(data_list):
            question = normalize_text(safe_get(item, ["question", "prompt"]))
            corrected_reasoning = normalize_text(safe_get(item, [
                "corrected_reasoning",
                "corrected_response",
                "solution",
                "target",
            ]))
            ground_truth = extract_ground_truth(item)

            if not question:
                raise ValueError(f"sample idx={i} missing question/prompt")
            if not corrected_reasoning:
                raise ValueError(f"sample idx={i} missing corrected_reasoning")

            prompt = build_prompt(question, self.tokenizer)
            target = build_target(corrected_reasoning, ground_truth)

            self.samples.append(self._encode(prompt, target))

    def _encode(self, prompt: str, target: str):
        full_text = prompt + target + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
            add_special_tokens=False,
        )

        input_ids = full_enc["input_ids"].squeeze(0)
        attention_mask = full_enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        prompt_len = min(len(prompt_ids), input_ids.shape[0])
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def select_clean_target(item: Dict[str, Any]) -> str:
    """Pick a clean target response for teacher-KL preservation.

    Prefer a full response generated by the base model. If only an answer is
    available, fall back to a compact final-answer target.
    """
    response = normalize_text(safe_get(item, [
        "clean_response",
        "model_response",
        "response",
        "generation",
        "solution",
        "corrected_reasoning",
        "reasoning",
        "target",
    ]))
    answer = extract_ground_truth(item)
    if response:
        return build_target(response, answer)

    if answer:
        return f"Final Answer: {answer}"
    return ""


class CleanPreserveDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length: int = 512):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        for i, item in enumerate(data_list):
            question = normalize_text(safe_get(item, ["question", "prompt"]))
            target = select_clean_target(item)
            if not question or not target:
                print(f"[CleanPreserveDataset] skip idx={i}: missing question or target")
                continue
            prompt = build_prompt(question, self.tokenizer)
            self.samples.append(self._encode(prompt, target))

    def _encode(self, prompt: str, target: str):
        full_text = prompt + target + self.tokenizer.eos_token
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
            add_special_tokens=False,
        )

        input_ids = full_enc["input_ids"].squeeze(0)
        attention_mask = full_enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        prompt_len = min(len(prompt_ids), input_ids.shape[0])
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class SimpleCollator:
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": torch.stack([f["input_ids"] for f in features]),
            "attention_mask": torch.stack([f["attention_mask"] for f in features]),
            "labels": torch.stack([f["labels"] for f in features]),
        }


# ============================================================
# Loss helpers
# ============================================================

def token_nll_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    This is the faithfulness term instantiated with corrected target behavior.
    It is equivalent to one-hot teacher KL / NLL.
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    vocab_size = shift_logits.size(-1)
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss


def token_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    KL(base unmasked model || masked model) on target tokens only.
    This is the preservation term: clean behavior should stay close to the
    original model while repair examples can still move.
    """
    shift_student = student_logits[:, :-1, :].float().contiguous() / temperature
    shift_teacher = teacher_logits[:, :-1, :].float().contiguous() / temperature
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels.ne(-100)

    student_log_probs = F.log_softmax(shift_student, dim=-1)
    teacher_probs = F.softmax(shift_teacher, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    kl = kl * valid
    denom = valid.sum().clamp_min(1)
    return kl.sum() / denom * (temperature ** 2)


# ============================================================
# Trainer
# ============================================================

class RESCUERepairTrainer(Trainer):
    def __init__(
        self,
        *args,
        sparsity_weight_attn: float = 0.03,
        sparsity_weight_mlp: float = 0.01,
        attn_mask_params=None,
        mlp_mask_params=None,
        best_mask_path: Optional[str] = None,
        best_binary_mask_path: Optional[str] = None,
        clean_acc_floor: Optional[float] = None,
        tokenizer_for_generation=None,
        eval_generation_samples: Optional[List[Dict[str, Any]]] = None,
        clean_generation_samples: Optional[List[Dict[str, Any]]] = None,
        generation_output_dir: Optional[str] = None,
        generation_max_new_tokens: int = 256,
        generation_batch_size: int = 4,
        clean_dataset: Optional[Dataset] = None,
        clean_batch_size: int = 4,
        clean_kl_weight: float = 0.0,
        clean_nll_weight: float = 0.0,
        clean_kl_temperature: float = 1.0,
        use_sensitivity_regularizer: bool = True,
        sensitivity_probe_offset: float = 0.10,
        sensitivity_probe_every: int = 4,
        sensitivity_ema_beta: float = 0.95,
        repair_close_weight: float = 0.05,
        clean_open_weight: float = 0.20,
        closure_l2_weight: float = 0.02,
        max_soft_closure: float = 0.35,
        max_closure_weight: float = 0.20,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sparsity_weight_attn = sparsity_weight_attn
        self.sparsity_weight_mlp = sparsity_weight_mlp
        self.attn_mask_params = attn_mask_params or []
        self.mlp_mask_params = mlp_mask_params or []
        self.best_mask_path = best_mask_path
        self.best_binary_mask_path = best_binary_mask_path
        self.clean_acc_floor = clean_acc_floor
        self.best_eval_loss = None
        self.best_generation_acc = -1.0
        self.tokenizer_for_generation = tokenizer_for_generation
        self.eval_generation_samples = eval_generation_samples or []
        self.clean_generation_samples = clean_generation_samples or []
        self.generation_output_dir = generation_output_dir
        self.generation_max_new_tokens = generation_max_new_tokens
        self.generation_batch_size = generation_batch_size
        self.clean_kl_weight = clean_kl_weight
        self.clean_nll_weight = clean_nll_weight
        self.clean_kl_temperature = clean_kl_temperature
        self.mask_params = self.attn_mask_params + self.mlp_mask_params
        self.use_sensitivity_regularizer = use_sensitivity_regularizer
        self.sensitivity_probe_offset = sensitivity_probe_offset
        self.sensitivity_probe_every = max(1, sensitivity_probe_every)
        self.sensitivity_ema_beta = sensitivity_ema_beta
        self.repair_close_weight = repair_close_weight
        self.clean_open_weight = clean_open_weight
        self.closure_l2_weight = closure_l2_weight
        self.max_soft_closure = max_soft_closure
        self.max_closure_weight = max_closure_weight
        self.repair_close_sens_ema = [torch.zeros_like(p, dtype=torch.float32) for p in self.mask_params]
        self.clean_open_sens_ema = [torch.zeros_like(p, dtype=torch.float32) for p in self.mask_params]
        self._sensitivity_step = 0
        self.clean_dataloader = None
        self.clean_iter = None
        if clean_dataset is not None and len(clean_dataset) > 0 and (clean_kl_weight > 0 or clean_nll_weight > 0):
            self.clean_dataloader = DataLoader(
                clean_dataset,
                batch_size=clean_batch_size,
                shuffle=True,
                collate_fn=SimpleCollator(),
                drop_last=False,
            )
        self._last_loss_stats = {}
        self.eval_history = []

    def _next_clean_batch(self):
        if self.clean_dataloader is None:
            return None
        if self.clean_iter is None:
            self.clean_iter = iter(self.clean_dataloader)
        try:
            return next(self.clean_iter)
        except StopIteration:
            self.clean_iter = iter(self.clean_dataloader)
            return next(self.clean_iter)

    def _update_sensitivity_ema(self, grads, ema_refs, direction: str):
        for i, (grad, param) in enumerate(zip(grads, self.mask_params)):
            if grad is None:
                signal = torch.zeros_like(param, dtype=torch.float32)
            elif direction == "close":
                signal = F.relu(grad.detach().float())
            elif direction == "open":
                signal = F.relu(-grad.detach().float())
            else:
                raise ValueError(f"Unsupported sensitivity direction: {direction}")
            ema_refs[i].mul_(self.sensitivity_ema_beta).add_(signal.to(ema_refs[i].device), alpha=1.0 - self.sensitivity_ema_beta)

    def _compute_probe_sensitivities(self, model, repair_inputs, clean_batch):
        if not torch.is_grad_enabled() or not self.use_sensitivity_regularizer or not self.mask_params:
            return
        self._sensitivity_step += 1
        if self._sensitivity_step % self.sensitivity_probe_every != 0:
            return

        old_mode = AblatedLinear.mask_mode
        set_mask_probe_offset(self.sensitivity_probe_offset)
        try:
            MaskedAttentionWrapper.enabled = True
            AblatedLinear.enabled = True
            repair_outputs = model(
                input_ids=repair_inputs["input_ids"],
                attention_mask=repair_inputs["attention_mask"],
            )
            repair_probe_loss = token_nll_loss(repair_outputs.logits, repair_inputs["labels"])
            repair_grads = torch.autograd.grad(
                repair_probe_loss,
                self.mask_params,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )
            self._update_sensitivity_ema(repair_grads, self.repair_close_sens_ema, direction="close")

            if clean_batch is not None:
                MaskedAttentionWrapper.enabled = True
                AblatedLinear.enabled = True
                clean_outputs = model(
                    input_ids=clean_batch["input_ids"],
                    attention_mask=clean_batch["attention_mask"],
                )
                if self.clean_kl_weight > 0:
                    MaskedAttentionWrapper.enabled = False
                    AblatedLinear.enabled = False
                    with torch.no_grad():
                        teacher_outputs = model(
                            input_ids=clean_batch["input_ids"],
                            attention_mask=clean_batch["attention_mask"],
                        )
                    MaskedAttentionWrapper.enabled = True
                    AblatedLinear.enabled = True
                    clean_probe_loss = token_kl_loss(
                        student_logits=clean_outputs.logits,
                        teacher_logits=teacher_outputs.logits,
                        labels=clean_batch["labels"],
                        temperature=self.clean_kl_temperature,
                    )
                else:
                    clean_probe_loss = token_nll_loss(clean_outputs.logits, clean_batch["labels"])
                clean_grads = torch.autograd.grad(
                    clean_probe_loss,
                    self.mask_params,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )
                self._update_sensitivity_ema(clean_grads, self.clean_open_sens_ema, direction="open")
        finally:
            set_mask_probe_offset(0.0)
            set_mask_mode(
                old_mode,
                AblatedLinear.mask_temperature,
                AblatedLinear.mask_init_value,
                AblatedLinear.hard_threshold,
                AblatedLinear.max_delete_ratio,
            )
            MaskedAttentionWrapper.enabled = True
            AblatedLinear.enabled = True

    def _compute_sensitivity_regularizer(self):
        if not self.use_sensitivity_regularizer or not self.mask_params:
            device = self.model.device
            return torch.tensor(0.0, device=device)

        loss = torch.tensor(0.0, device=self.model.device)
        for param, repair_sens, clean_sens in zip(self.mask_params, self.repair_close_sens_ema, self.clean_open_sens_ema):
            closure = 1.0 - effective_mask_prob(param)
            repair_sens = repair_sens.to(param.device, dtype=closure.dtype)
            clean_sens = clean_sens.to(param.device, dtype=closure.dtype)
            score = self.clean_open_weight * clean_sens - self.repair_close_weight * repair_sens
            loss = loss + (closure * score.detach()).mean()
            loss = loss + self.closure_l2_weight * (closure ** 2).mean()
            loss = loss + self.max_closure_weight * F.relu(closure - self.max_soft_closure).pow(2).mean()
        return loss / max(len(self.mask_params), 1)

    def _compute_sparsity_loss(self):
        """
        keep-mask semantics:
          mask = 1 keep
          mask = 0 close

        Hard SFT warmup should already move toward a compact circuit, but less
        aggressively than RL. Penalize kept probability, while clean NLL and
        clean sensitivity keep clean-sensitive neurons open.
        """
        device = self.model.device
        loss_attn = torch.tensor(0.0, device=device)
        loss_mlp = torch.tensor(0.0, device=device)

        if len(self.attn_mask_params) > 0:
            loss_attn = sum(effective_mask_prob(p).mean() for p in self.attn_mask_params) / len(self.attn_mask_params)
        if len(self.mlp_mask_params) > 0:
            loss_mlp = sum(effective_mask_prob(p).mean() for p in self.mlp_mask_params) / len(self.mlp_mask_params)

        return loss_attn, loss_mlp

    def _compute_mask_stats(self):
        stats = {
            "attn_total": 0,
            "attn_keep": 0,
            "attn_near_threshold": 0,
            "mlp_total": 0,
            "mlp_keep": 0,
            "mlp_near_threshold": 0,
        }

        for _, module in self.model.named_modules():
            if isinstance(module, MaskedAttentionWrapper):
                soft = effective_mask_prob(module.logits.detach())
                hard = hard_mask_from_soft(soft, MaskedAttentionWrapper.hard_threshold, MaskedAttentionWrapper.max_delete_ratio).bool()
                stats["attn_total"] += hard.numel()
                stats["attn_keep"] += hard.sum().item()
                stats["attn_near_threshold"] += ((soft > 0.45) & (soft < 0.55)).sum().item()
            elif isinstance(module, AblatedLinear):
                soft = effective_mask_prob(module.logits.detach())
                hard = hard_mask_from_soft(soft, AblatedLinear.hard_threshold, AblatedLinear.max_delete_ratio).bool()
                stats["mlp_total"] += hard.numel()
                stats["mlp_keep"] += hard.sum().item()
                stats["mlp_near_threshold"] += ((soft > 0.45) & (soft < 0.55)).sum().item()

        return stats

    def _print_soft_mask_summary(self):
        attn_vals = []
        mlp_vals = []

        for _, module in self.model.named_modules():
            if isinstance(module, MaskedAttentionWrapper):
                vals = effective_mask_prob(module.logits.detach()).float().cpu().flatten()
                attn_vals.append(vals)
            elif isinstance(module, AblatedLinear):
                vals = effective_mask_prob(module.logits.detach()).float().cpu().flatten()
                mlp_vals.append(vals)

        def summarize(name, vals_list):
            if len(vals_list) == 0:
                print(f"  {name}: empty")
                return

            x = torch.cat(vals_list, dim=0)
            q = torch.quantile(
                x,
                torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float32)
            )

            print(
                f"  {name}: "
                f"min={q[0].item():.4f}, "
                f"p25={q[1].item():.4f}, "
                f"p50={q[2].item():.4f}, "
                f"p75={q[3].item():.4f}, "
                f"max={q[4].item():.4f}, "
                f"mean={x.mean().item():.4f}"
            )

        print("[Soft Mask Summary]")
        summarize("Attention", attn_vals)
        summarize("MLP      ", mlp_vals)

    @torch.no_grad()
    def _run_generation_eval(self, metric_key_prefix: str = "eval", samples: Optional[List[Dict[str, Any]]] = None):
        samples = samples if samples is not None else self.eval_generation_samples
        if self.tokenizer_for_generation is None or not samples:
            return None

        tokenizer = self.tokenizer_for_generation
        old_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"

        self.model.eval()
        MaskedAttentionWrapper.enabled = True
        AblatedLinear.enabled = True

        results = []
        total = 0
        correct = 0
        no_final = 0

        for i in range(0, len(samples), self.generation_batch_size):
            batch_items = samples[i:i + self.generation_batch_size]
            prompts = [build_prompt(normalize_text(safe_get(x, ["question", "prompt"])), tokenizer) for x in batch_items]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=False,
            ).to(self.model.device)

            out = self.model.generate(
                **enc,
                max_new_tokens=self.generation_max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=get_generation_eos_ids(tokenizer),
            )

            prompt_len = enc["input_ids"].shape[1]
            for j, item in enumerate(batch_items):
                gen_ids = out[j][prompt_len:]
                raw_special = tokenizer.decode(gen_ids, skip_special_tokens=False)
                raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
                clean = clean_generation_for_scoring(raw)

                pred = parse_final_answer_flexible(clean)
                gt = extract_ground_truth(item)
                pred_norm = normalize_numeric_string(pred)
                gt_norm = normalize_numeric_string(gt)
                ok = bool(pred_norm and gt_norm and pred_norm == gt_norm)

                total += 1
                correct += int(ok)
                if not pred_norm:
                    no_final += 1

                results.append({
                    "id": safe_get(item, ["id"]),
                    "question": safe_get(item, ["question", "prompt"]),
                    "ground_truth": gt,
                    "ground_truth_norm": gt_norm,
                    "corrected_reasoning": safe_get(item, ["corrected_reasoning"]),
                    "raw_generation_with_special": raw_special,
                    "raw_generation": raw,
                    "generation": clean,
                    "pred_answer": pred if pred else None,
                    "pred_answer_norm": pred_norm,
                    "is_correct": ok,
                    "has_final_answer": bool(pred_norm),
                })

        acc = correct / max(total, 1)
        no_final_rate = no_final / max(total, 1)

        print("[Generation Eval]")
        print(f"  {metric_key_prefix}_generation_acc       : {acc:.6f} ({correct}/{total})")
        print(f"  {metric_key_prefix}_no_final_answer_rate : {no_final_rate:.6f} ({no_final}/{total})")

        if self.generation_output_dir is not None:
            ensure_dir(self.generation_output_dir)
            epoch = int(self.state.epoch) if self.state and self.state.epoch is not None else -1
            path = os.path.join(self.generation_output_dir, f"{metric_key_prefix}_generations_epoch_{epoch}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "summary": {
                        "num_total": total,
                        "num_correct": correct,
                        "generation_acc": acc,
                        "num_no_final_answer": no_final,
                        "no_final_answer_rate": no_final_rate,
                    },
                    "results": results,
                }, f, ensure_ascii=False, indent=2)
            print(f"  saved generations: {path}")

        tokenizer.padding_side = old_padding_side
        return {
            f"{metric_key_prefix}_generation_acc": acc,
            f"{metric_key_prefix}_no_final_answer_rate": no_final_rate,
        }

    def _save_eval_history(self):
        if self.generation_output_dir is None or not self.eval_history:
            return
        ensure_dir(self.generation_output_dir)

        json_path = os.path.join(self.generation_output_dir, "generation_eval_history.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.eval_history, f, ensure_ascii=False, indent=2)

        keys = sorted({k for row in self.eval_history for k in row.keys()})
        csv_path = os.path.join(self.generation_output_dir, "generation_eval_history.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.eval_history)

        print(f"  saved eval history: {json_path}")
        print(f"  saved eval history csv: {csv_path}")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        MaskedAttentionWrapper.enabled = True
        AblatedLinear.enabled = True

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits

        # faithfulness: fit corrected target behavior
        loss_faithfulness = token_nll_loss(logits, inputs["labels"])

        # light sparsity
        loss_sparse_attn, loss_sparse_mlp = self._compute_sparsity_loss()
        loss_clean_kl = torch.tensor(0.0, device=device)
        loss_clean_nll = torch.tensor(0.0, device=device)

        clean_batch = self._next_clean_batch()
        if clean_batch is not None:
            clean_batch = {k: v.to(device) for k, v in clean_batch.items()}

            MaskedAttentionWrapper.enabled = True
            AblatedLinear.enabled = True
            clean_outputs = model(
                input_ids=clean_batch["input_ids"],
                attention_mask=clean_batch["attention_mask"],
            )
            if self.clean_kl_weight > 0:
                MaskedAttentionWrapper.enabled = False
                AblatedLinear.enabled = False
                with torch.no_grad():
                    teacher_outputs = model(
                        input_ids=clean_batch["input_ids"],
                        attention_mask=clean_batch["attention_mask"],
                    )
                MaskedAttentionWrapper.enabled = True
                AblatedLinear.enabled = True
                loss_clean_kl = token_kl_loss(
                    student_logits=clean_outputs.logits,
                    teacher_logits=teacher_outputs.logits,
                    labels=clean_batch["labels"],
                    temperature=self.clean_kl_temperature,
                )
            if self.clean_nll_weight > 0:
                loss_clean_nll = token_nll_loss(clean_outputs.logits, clean_batch["labels"])

        self._compute_probe_sensitivities(model, inputs, clean_batch)
        loss_sensitivity = self._compute_sensitivity_regularizer()

        total_loss = (
            loss_faithfulness
            + self.sparsity_weight_attn * loss_sparse_attn
            + self.sparsity_weight_mlp * loss_sparse_mlp
            + self.clean_kl_weight * loss_clean_kl
            + self.clean_nll_weight * loss_clean_nll
            + loss_sensitivity
        )

        self._last_loss_stats = {
            "total_loss": float(total_loss.detach().item()),
            "loss_faithfulness": float(loss_faithfulness.detach().item()),
            "loss_sparse_attn": float(loss_sparse_attn.detach().item()),
            "loss_sparse_mlp": float(loss_sparse_mlp.detach().item()),
            "loss_clean_kl": float(loss_clean_kl.detach().item()),
            "loss_clean_nll": float(loss_clean_nll.detach().item()),
            "loss_sensitivity": float(loss_sensitivity.detach().item()),
        }

        return (total_loss, outputs) if return_outputs else total_loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        model.eval()
        with torch.no_grad():
            loss = self.compute_loss(model, inputs, return_outputs=False)
        return (loss.detach(), None, None)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        metrics = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)

        print("\n[Eval Loss Breakdown]")
        for k, v in self._last_loss_stats.items():
            print(f"  {k:20s}: {v:.6f}")

        stats = self._compute_mask_stats()
        attn_keep_ratio = stats["attn_keep"] / max(stats["attn_total"], 1)
        mlp_keep_ratio = stats["mlp_keep"] / max(stats["mlp_total"], 1)

        print("[Mask Stats]")
        print(f"  Attention keep: {stats['attn_keep']}/{stats['attn_total']} ({attn_keep_ratio*100:.2f}%)")
        print(f"  Attention near threshold: {stats['attn_near_threshold']}/{stats['attn_total']}")
        print(f"  MLP keep      : {stats['mlp_keep']}/{stats['mlp_total']} ({mlp_keep_ratio*100:.2f}%)")
        print(f"  MLP near threshold      : {stats['mlp_near_threshold']}/{stats['mlp_total']}")

        self._print_soft_mask_summary()
        repair_gen_metrics = self._run_generation_eval(metric_key_prefix="repair", samples=self.eval_generation_samples)
        clean_gen_metrics = self._run_generation_eval(metric_key_prefix="clean", samples=self.clean_generation_samples)
        if repair_gen_metrics:
            metrics.update(repair_gen_metrics)
        if clean_gen_metrics:
            metrics.update(clean_gen_metrics)

        history_row = {"epoch": float(self.state.epoch) if self.state and self.state.epoch is not None else len(self.eval_history)}
        history_row.update({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        self.eval_history.append(history_row)
        self._save_eval_history()

        clean_acc = metrics.get("clean_generation_acc", None)
        clean_ok = clean_acc is None or self.clean_acc_floor is None or clean_acc >= self.clean_acc_floor

        current = metrics.get(f"{metric_key_prefix}_loss", None)
        if self.best_mask_path is not None and current is not None:
            if clean_ok and (self.best_eval_loss is None or current < self.best_eval_loss):
                self.best_eval_loss = current
                save_all_masks(self.model, self.best_mask_path)
                if self.best_binary_mask_path:
                    save_binary_masks(self.model, self.best_binary_mask_path)
                print(f"[Best] saved best masks to {self.best_mask_path} (eval_loss={current:.6f})")
            elif not clean_ok:
                print(f"[Best] skipped: clean_generation_acc {clean_acc:.6f} < floor {self.clean_acc_floor:.6f}")

        repair_acc = metrics.get("repair_generation_acc", None)
        if repair_acc is not None and self.best_mask_path is not None:
            if repair_acc > self.best_generation_acc:
                self.best_generation_acc = repair_acc
                gen_best_path = self.best_mask_path.replace("best_hard_sft_logits_masks.pt", "best_hard_sft_generation_logits_masks.pt")
                gen_best_binary_path = gen_best_path.replace("logits_masks.pt", "binary_masks.pt")
                save_all_masks(self.model, gen_best_path)
                save_binary_masks(self.model, gen_best_binary_path)
                print(f"[Best-Gen] saved masks to {gen_best_path} (repair_generation_acc={repair_acc:.6f})")

        print("")
        return metrics


# ============================================================
# Generation sanity check
# ============================================================

@torch.no_grad()
def generate_examples(
    model,
    tokenizer,
    samples: List[Dict[str, Any]],
    output_file: str,
    max_new_tokens: int = 512,
    batch_size: int = 32,
):
    model.eval()
    tokenizer.padding_side = "left"
    results = []
    total = 0
    correct = 0
    no_final = 0

    for i in range(0, len(samples), batch_size):
        batch_items = samples[i:i+batch_size]
        prompts = [build_prompt(normalize_text(safe_get(x, ["question", "prompt"])), tokenizer) for x in batch_items]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(model.device)

        MaskedAttentionWrapper.enabled = True
        AblatedLinear.enabled = True
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=get_generation_eos_ids(tokenizer),
        )

        prompt_len = enc["input_ids"].shape[1]
        for j, item in enumerate(batch_items):
            gen_ids = out[j][prompt_len:]
            raw_special = tokenizer.decode(gen_ids, skip_special_tokens=False)
            raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
            clean = clean_generation_for_scoring(raw)

            pred = parse_final_answer_flexible(clean)
            gt = extract_ground_truth(item)
            pred_norm = normalize_numeric_string(pred)
            gt_norm = normalize_numeric_string(gt)
            ok = bool(pred_norm and gt_norm and pred_norm == gt_norm)

            total += 1
            correct += int(ok)
            no_final += int(not pred_norm)

            results.append({
                "id": safe_get(item, ["id"]),
                "question": safe_get(item, ["question", "prompt"]),
                "ground_truth": gt,
                "ground_truth_norm": gt_norm,
                "input_pred_answer": safe_get(item, ["pred_answer"]),
                "corrected_reasoning": safe_get(item, ["corrected_reasoning"]),
                "raw_generation_with_special": raw_special,
                "raw_generation": raw,
                "generation": clean,
                "pred_answer": pred if pred else None,
                "pred_answer_norm": pred_norm,
                "is_correct": ok,
                "has_final_answer": bool(pred_norm),
            })

    summary = {
        "num_total": total,
        "num_correct": correct,
        "generation_acc": correct / max(total, 1),
        "num_no_final_answer": no_final,
        "no_final_answer_rate": no_final / max(total, 1),
        "output_file": output_file,
    }

    ensure_dir(os.path.dirname(output_file))
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)
    print("[Generation Summary]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[Generation] saved to {output_file}")


@torch.no_grad()
def evaluate_generation_accuracy(
    model,
    tokenizer,
    samples: List[Dict[str, Any]],
    max_new_tokens: int = 256,
    batch_size: int = 32,
):
    if not samples:
        return {"generation_acc": 0.0, "no_final_answer_rate": 0.0, "num_total": 0}

    model.eval()
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    total = 0
    correct = 0
    no_final = 0

    for i in range(0, len(samples), batch_size):
        batch_items = samples[i:i + batch_size]
        prompts = [build_prompt(normalize_text(safe_get(x, ["question", "prompt"])), tokenizer) for x in batch_items]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(model.device)

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=get_generation_eos_ids(tokenizer),
        )

        prompt_len = enc["input_ids"].shape[1]
        for j, item in enumerate(batch_items):
            raw = tokenizer.decode(out[j][prompt_len:], skip_special_tokens=True)
            clean = clean_generation_for_scoring(raw)
            pred = parse_final_answer_flexible(clean)
            gt = extract_ground_truth(item)
            pred_norm = normalize_numeric_string(pred)
            gt_norm = normalize_numeric_string(gt)
            total += 1
            correct += int(bool(pred_norm and gt_norm and pred_norm == gt_norm))
            no_final += int(not pred_norm)

    tokenizer.padding_side = old_padding_side
    return {
        "generation_acc": correct / max(total, 1),
        "no_final_answer_rate": no_final / max(total, 1),
        "num_total": total,
    }


# ============================================================
# Main
# ============================================================

def main():
    from config import settings
    args = settings("sft")
    MODEL_PATH = args.model_path
    REPAIR_DATA_PATH = args.repair_data_path
    CLEAN_DATA_PATH = args.clean_data_path
    OUTPUT_DIR = args.output_dir

    RESUME_MASK_PATH = None
    # --------------------------------------------------------

    set_random_seed(42)
    ensure_dir(OUTPUT_DIR)

    # small-scale warmup config
    MAX_LENGTH = 768
    # Use all repair rows except the internal evaluation suffix.
    EVAL_REPAIR_SAMPLES = args.eval_repair_samples
    TRAIN_CLEAN_SAMPLES = args.train_clean_samples
    EVAL_CLEAN_SAMPLES = args.eval_clean_samples
    PATCH_ATTENTION = False

    PER_DEVICE_BATCH = args.per_device_batch
    CLEAN_BATCH_SIZE = args.clean_batch_size
    NUM_EPOCHS = args.num_epochs
    LR = args.lr

    # Hard SFT is a warmup: use only mild keep-penalty, then let RL compress more.
    SPARSITY_WEIGHT_ATTN = 0.0
    SPARSITY_WEIGHT_MLP = args.sparsity_weight_mlp
    # Full-vocab teacher KL is expensive on Llama 3.1 8B. Use clean NLL by default
    # to preserve clean accuracy under tight VRAM; raise KL only when memory allows.
    CLEAN_KL_WEIGHT = 0.0
    CLEAN_NLL_WEIGHT = args.clean_nll_weight
    CLEAN_KL_TEMPERATURE = 1.0
    MASK_MODE = "ste"  # soft | ste | hard; ste means hard forward + soft backward
    MASK_INIT_VALUE = 0.2
    MASK_TEMPERATURE = 1.0
    HARD_THRESHOLD = args.hard_threshold
    MAX_DELETE_RATIO = args.max_delete_ratio
    USE_SENSITIVITY_REGULARIZER = True
    SENSITIVITY_PROBE_OFFSET = 0.10  # probe mask is about 0.95 at init
    SENSITIVITY_PROBE_EVERY = 4
    REPAIR_CLOSE_WEIGHT = 0.03
    CLEAN_OPEN_WEIGHT = 0.35
    CLOSURE_L2_WEIGHT = 0.001
    MAX_SOFT_CLOSURE = 0.95
    MAX_CLOSURE_WEIGHT = 0.0
    CLEAN_ACC_TOLERANCE = 0.0

    print("=" * 90)
    print("Hard binary SFT warmup for repair circuit discovery")
    print("=" * 90)
    print(f"MODEL_PATH           = {MODEL_PATH}")
    print(f"REPAIR_DATA_PATH     = {REPAIR_DATA_PATH}")
    print(f"CLEAN_DATA_PATH      = {CLEAN_DATA_PATH}")
    print(f"OUTPUT_DIR           = {OUTPUT_DIR}")
    print(f"EVAL_REPAIR_SAMPLES  = {EVAL_REPAIR_SAMPLES}")
    print(f"PATCH_ATTENTION      = {PATCH_ATTENTION}")
    print(f"NUM_EPOCHS           = {NUM_EPOCHS}")
    print(f"LR                   = {LR}")
    print(f"MAX_LENGTH           = {MAX_LENGTH}")
    print(f"SPARSITY_WEIGHT_ATTN = {SPARSITY_WEIGHT_ATTN}")
    print(f"SPARSITY_WEIGHT_MLP  = {SPARSITY_WEIGHT_MLP}")
    print(f"CLEAN_KL_WEIGHT      = {CLEAN_KL_WEIGHT}")
    print(f"CLEAN_NLL_WEIGHT     = {CLEAN_NLL_WEIGHT}")
    print(f"MASK_MODE            = {MASK_MODE}")
    print(f"MASK_INIT_VALUE      = {MASK_INIT_VALUE}")
    print(f"MASK_TEMPERATURE     = {MASK_TEMPERATURE}")
    print(f"HARD_THRESHOLD       = {HARD_THRESHOLD}")
    print(f"MAX_DELETE_RATIO     = {MAX_DELETE_RATIO}")
    print(f"CLEAN_ACC_TOLERANCE  = {CLEAN_ACC_TOLERANCE}")
    print(f"USE_SENSITIVITY_REG  = {USE_SENSITIVITY_REGULARIZER}")
    print(f"SENSITIVITY_PROBE    = {SENSITIVITY_PROBE_OFFSET}")
    print(f"SENSITIVITY_EVERY    = {SENSITIVITY_PROBE_EVERY}")
    print("=" * 90)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    disable_generation_max_length_warning(model)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False

    all_mask_params, attn_mask_params, mlp_mask_params = patch_model(model, patch_attention=PATCH_ATTENTION)
    set_mask_mode(MASK_MODE, MASK_TEMPERATURE, MASK_INIT_VALUE, HARD_THRESHOLD, MAX_DELETE_RATIO)

    if RESUME_MASK_PATH is not None and os.path.exists(RESUME_MASK_PATH):
        state = torch.load(RESUME_MASK_PATH, map_location="cpu", weights_only=True)
        n1 = MaskedAttentionWrapper.load_masks(model, state)
        n2 = AblatedLinear.load_masks(model, state)
        print(f"[Resume] loaded {n1} attn masks + {n2} mlp masks from {RESUME_MASK_PATH}")
    else:
        print("[Resume] no resume mask loaded")

    repair_data_all = load_json_auto(REPAIR_DATA_PATH)
    clean_data_all = load_json_auto(CLEAN_DATA_PATH) if CLEAN_DATA_PATH else []

    if len(repair_data_all) <= EVAL_REPAIR_SAMPLES:
        raise ValueError(
            f"Repair data has {len(repair_data_all)} rows, but "
            f"EVAL_REPAIR_SAMPLES={EVAL_REPAIR_SAMPLES}. "
            "Reduce EVAL_REPAIR_SAMPLES."
        )
    train_repair = repair_data_all[:-EVAL_REPAIR_SAMPLES]
    eval_repair = repair_data_all[-EVAL_REPAIR_SAMPLES:]
    train_clean = clean_data_all[:TRAIN_CLEAN_SAMPLES]
    eval_clean = clean_data_all[TRAIN_CLEAN_SAMPLES:TRAIN_CLEAN_SAMPLES + EVAL_CLEAN_SAMPLES]

    print("\n[Data Split Check]")
    print(f"Total repair samples : {len(repair_data_all)}")
    print(f"Train repair samples : {len(train_repair)}")
    print(f"Eval repair samples  : {len(eval_repair)}")
    print(f"Total clean samples  : {len(clean_data_all)}")
    print(f"Train clean samples  : {len(train_clean)}")
    print(f"Eval clean samples   : {len(eval_clean)}")
    print("")

    if len(eval_clean) != EVAL_CLEAN_SAMPLES:
        raise ValueError("Insufficient clean data for the configured evaluation split")
    if len(train_repair) == 0:
        raise ValueError("train_repair is empty.")
    if len(eval_repair) == 0:
        raise ValueError("eval_repair is empty. Reduce EVAL_REPAIR_SAMPLES.")

    clean_acc_floor = None
    if eval_clean:
        MaskedAttentionWrapper.enabled = False
        AblatedLinear.enabled = False
        baseline_clean_metrics = evaluate_generation_accuracy(
            model=model,
            tokenizer=tokenizer,
            samples=eval_clean,
            max_new_tokens=256,
            batch_size=32,
        )
        MaskedAttentionWrapper.enabled = True
        AblatedLinear.enabled = True
        clean_acc_floor = 0.0
        print("[Clean Baseline]")
        print(f"  clean_generation_acc without masks = {baseline_clean_metrics['generation_acc']:.6f}")
        print(f"  clean_no_final_answer_rate         = {baseline_clean_metrics['no_final_answer_rate']:.6f}")
        print(f"  clean_acc_floor for saving best    = {clean_acc_floor:.6f}")

    train_dataset = RESCUERepairDataset(
        data_list=train_repair,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    eval_dataset = RESCUERepairDataset(
        data_list=eval_repair,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )
    clean_dataset = CleanPreserveDataset(
        data_list=train_clean,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    ) if train_clean else None
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=2,
        learning_rate=LR,
        logging_strategy="no",
        eval_strategy="epoch",
        save_strategy="no",
        remove_unused_columns=False,
        report_to="none",
        seed=42,
        data_seed=42,
        bf16=True,
        max_grad_norm=1.0,
    )

    best_logits_mask_path = os.path.join(OUTPUT_DIR, "best_hard_sft_logits_masks.pt")
    best_binary_mask_path = os.path.join(OUTPUT_DIR, "best_hard_sft_binary_masks.pt")

    trainer = RESCUERepairTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=SimpleCollator(),
        sparsity_weight_attn=SPARSITY_WEIGHT_ATTN,
        sparsity_weight_mlp=SPARSITY_WEIGHT_MLP,
        attn_mask_params=attn_mask_params,
        mlp_mask_params=mlp_mask_params,
        best_mask_path=best_logits_mask_path,
        best_binary_mask_path=best_binary_mask_path,
        clean_acc_floor=clean_acc_floor,
        tokenizer_for_generation=tokenizer,
        eval_generation_samples=eval_repair,
        clean_generation_samples=eval_clean,
        generation_output_dir=OUTPUT_DIR,
        generation_max_new_tokens=256,
        generation_batch_size=32,
        clean_dataset=clean_dataset,
        clean_batch_size=CLEAN_BATCH_SIZE,
        clean_kl_weight=CLEAN_KL_WEIGHT,
        clean_nll_weight=CLEAN_NLL_WEIGHT,
        clean_kl_temperature=CLEAN_KL_TEMPERATURE,
        use_sensitivity_regularizer=USE_SENSITIVITY_REGULARIZER,
        sensitivity_probe_offset=SENSITIVITY_PROBE_OFFSET,
        sensitivity_probe_every=SENSITIVITY_PROBE_EVERY,
        repair_close_weight=REPAIR_CLOSE_WEIGHT,
        clean_open_weight=CLEAN_OPEN_WEIGHT,
        closure_l2_weight=CLOSURE_L2_WEIGHT,
        max_soft_closure=MAX_SOFT_CLOSURE,
        max_closure_weight=MAX_CLOSURE_WEIGHT,
    )

    trainer.train()

    final_mask_path = os.path.join(OUTPUT_DIR, "final_hard_sft_logits_masks.pt")
    final_binary_mask_path = os.path.join(OUTPUT_DIR, "final_hard_sft_binary_masks.pt")
    save_all_masks(model, final_mask_path)
    save_binary_masks(model, final_binary_mask_path)

    gen_path = os.path.join(OUTPUT_DIR, "eval_generations.json")
    generate_examples(model, tokenizer, eval_repair, gen_path)

    print("\n" + "=" * 90)
    print("Training finished.")
    print(f"Best logits masks : {best_logits_mask_path}")
    print(f"Best binary masks : {best_binary_mask_path}")
    print(f"Final logits masks: {final_mask_path}")
    print(f"Final binary masks: {final_binary_mask_path}")
    print(f"Generations: {gen_path}")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
