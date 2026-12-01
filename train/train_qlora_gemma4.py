"""Kaggle 2x T4 QLoRA trainer for google/gemma-4-E4B-it on ShlokaBench RAG-SFT data."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "eval"), str(ROOT / "rag")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from corpus_io import load_jsonl, resolve_data_path  # noqa: E402
from judge import get_env_var  # noqa: E402


def format_chat_texts(tokenizer, messages: list[dict]) -> tuple[str, str]:
    """Return (prompt_text, full_text) handling enable_thinking and system-role fallbacks."""
    prompt_msgs = messages[:-1]

    def _apply(msgs: list[dict], add_gen: bool) -> str:
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=add_gen,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=add_gen,
            )

    try:
        return _apply(prompt_msgs, True), _apply(messages, False)
    except Exception:
        sys_txt = ""
        user_txt = ""
        ans_txt = ""
        for m in messages:
            if m["role"] == "system":
                sys_txt = m["content"]
            elif m["role"] == "user":
                user_txt = m["content"]
            elif m["role"] == "assistant":
                ans_txt = m["content"]
        merged_user = f"{sys_txt}\n\n{user_txt}".strip()
        p_msgs = [{"role": "user", "content": merged_user}]
        f_msgs = p_msgs + [{"role": "assistant", "content": ans_txt}]
        return _apply(p_msgs, True), _apply(f_msgs, False)


def encode_sft_example(tokenizer, messages: list[dict], max_length: int = 1280) -> dict[str, list[int]]:
    """Tokenize conversation with assistant-only loss masking (-100 on prompt tokens)."""
    prompt_text, full_text = format_chat_texts(tokenizer, messages)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    if full_text.startswith(prompt_text):
        ans_suffix = full_text[len(prompt_text) :]
        ans_ids = tokenizer(ans_suffix, add_special_tokens=False)["input_ids"]
    else:
        ans_raw = messages[-1]["content"]
        ans_ids = tokenizer(ans_raw, add_special_tokens=False)["input_ids"]
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
            ans_ids = ans_ids + [eos_id]

    if not ans_ids:
        ans_ids = tokenizer(messages[-1]["content"], add_special_tokens=False)["input_ids"]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
        ans_ids = ans_ids + [eos_id]

    # Never truncate the assistant response; trim prompt context middle if > max_length
    keep_ans = ans_ids[:max_length]
    avail_prompt = max_length - len(keep_ans)
    if len(prompt_ids) > avail_prompt:
        if avail_prompt <= 0:
            prompt_ids = []
        else:
            tail_len = min(192, avail_prompt // 2)
            head_len = avail_prompt - tail_len
            prompt_ids = prompt_ids[:head_len] + (prompt_ids[-tail_len:] if tail_len > 0 else [])

    input_ids = prompt_ids + keep_ans
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + keep_ans
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def find_text_lora_targets(model) -> list[str]:
    """Select ONLY text-decoder attention/MLP 4-bit/Linear modules, excluding multimodal towers."""
    import bitsandbytes as bnb
    import torch

    allow_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    ban_substrings = ("vision", "audio", "multimodal", "multi_modal", "lm_head", "embed")

    targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, (torch.nn.Linear, bnb.nn.Linear4bit)):
            continue
        low = name.lower()
        if any(b in low for b in ban_substrings):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in allow_suffixes:
            targets.append(name)
    targets = sorted(set(targets))
    if not targets:
        raise RuntimeError("No text-only LoRA target modules matched!")
    return targets


def offload_multimodal_towers_to_cpu(model) -> list[str]:
    """Move vision/audio towers and embeddings to CPU immediately after loading."""
    import torch

    moved: list[str] = []
    containers = [model]
    if hasattr(model, "model"):
        containers.append(model.model)
    for owner in containers:
        for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if hasattr(owner, attr):
                sub = getattr(owner, attr)
                if sub is not None and isinstance(sub, torch.nn.Module):
                    sub.to("cpu")
                    for p in sub.parameters():
                        p.requires_grad = False
                    moved.append(attr)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return moved


def load_gemma4_qlora(model_id: str, r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    """Load Gemma-4-E4B-it in NF4 across 2x T4 with manual k-bit prep & text-only LoRA."""
    import bitsandbytes as bnb  # noqa: F401
    from peft import LoraConfig, get_peft_model
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:  # pragma: no cover
        AutoModelForImageTextToText = None  # type: ignore[assignment]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except Exception:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    max_memory = {0: "6GiB", 1: "11GiB"} if torch.cuda.device_count() >= 2 else None
    load_kwargs: dict = {
        "quantization_config": bnb_cfg,
        "torch_dtype": torch.float16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except (ValueError, KeyError, OSError):
        if AutoModelForImageTextToText is None:
            raise
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

    moved = offload_multimodal_towers_to_cpu(model)
    print(f"Offloaded multimodal modules to CPU: {moved}", flush=True)

    # Manual k-bit prep (skip prepare_model_for_kbit_training to avoid fp32 cast OOM on 2x T4)
    for p in model.parameters():
        p.requires_grad = False
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    targets = find_text_lora_targets(model)
    print(f"Matched {len(targets)} text-only LoRA target modules.", flush=True)

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model, tokenizer


def evaluate_val_loss(model, val_encoded: list[dict[str, list[int]]], device) -> float:
    import torch

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for ex in val_encoded:
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
            n_tok = int((labels != -100).sum().item())
            if n_tok == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss_val = float(out.loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError("Non-finite validation loss detected!")
            total_loss += loss_val * n_tok
            total_tokens += n_tok
    model.train()
    return total_loss / max(1, total_tokens)


def _run_smoke_test(args) -> None:
    """Verify formatting, assistant-only masking, and optional 2-step GPU QLoRA training."""
    import torch

    dummy_rows = [
        {
            "messages": [
                {"role": "system", "content": "Answer concisely using only the verses."},
                {"role": "user", "content": "### Retrieved Verses\n[BG.02.47] Do your duty.\n\n### Question\nWhat should one do?"},
                {"role": "assistant", "content": "Perform your prescribed duty [BG.02.47]."},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "Answer concisely using only the verses."},
                {"role": "user", "content": "### Retrieved Verses\n[BG.03.14] Rain causes food.\n\n### Question\nWhat is the exact year?"},
                {"role": "assistant", "content": "The provided verses do not contain this information."},
            ]
        },
    ]

    if not torch.cuda.is_available():
        print("CUDA unavailable — running offline tokenizer/masking smoke check only.", flush=True)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        for i, r in enumerate(dummy_rows):
            enc = encode_sft_example(tok, r["messages"], max_length=args.max_length)
            n_ans = sum(1 for x in enc["labels"] if x != -100)
            assert n_ans > 0 and len(enc["input_ids"]) == len(enc["labels"])
            print(f"  Smoke item {i}: total_tokens={len(enc['input_ids'])}, masked_prompt={len(enc['labels'])-n_ans}, ans_tokens={n_ans}")
        print("SMOKE TEST (CPU tokenizer + assistant masking): PASSED")
        return

    model, tok = load_gemma4_qlora(args.model)
    train_enc = [encode_sft_example(tok, r["messages"], max_length=args.max_length) for r in dummy_rows]
    val_enc = list(train_enc)
    _train_loop(model, tok, train_enc, val_enc, args, epochs_override=1, smoke=True)
    print("SMOKE TEST (2 train + 2 val GPU QLoRA steps): PASSED")


def _train_loop(
    model,
    tokenizer,
    train_encoded: list[dict[str, list[int]]],
    val_encoded: list[dict[str, list[int]]],
    args,
    epochs_override: int | None = None,
    smoke: bool = False,
) -> dict:
    import bitsandbytes as bnb
    import torch
    from transformers import get_cosine_schedule_with_warmup

    epochs = epochs_override if epochs_override is not None else args.epochs
    grad_accum = 1 if smoke else args.grad_accum
    eval_every = 2 if smoke else args.eval_every

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, math.ceil(len(train_encoded) / grad_accum))
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * total_opt_steps)) if not smoke else 1
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    input_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    global_opt_step = 0
    history: list[dict] = []
    t_start = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        indices = list(range(len(train_encoded)))
        rng.shuffle(indices)
        running_loss = 0.0
        micro_in_window = 0

        for step_idx, ex_idx in enumerate(indices, start=1):
            ex = train_encoded[ex_idx]
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=input_device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=input_device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=input_device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=input_device.type == "cuda"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                raw_loss = outputs.loss
                loss = raw_loss / grad_accum

            raw_val = float(raw_loss.item())
            if not math.isfinite(raw_val):
                raise RuntimeError(f"NaN/Inf loss at epoch={epoch} step={step_idx}")

            scaler.scale(loss).backward()
            running_loss += raw_val
            micro_in_window += 1

            is_step_boundary = (step_idx % grad_accum == 0) or (step_idx == len(indices))
            if not is_step_boundary:
                continue

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_opt_step += 1

            avg_tr = running_loss / max(1, micro_in_window)
            running_loss = 0.0
            micro_in_window = 0
            if global_opt_step % 10 == 0 or global_opt_step == 1 or global_opt_step == total_opt_steps:
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [E{epoch} | step {global_opt_step}/{total_opt_steps}] "
                    f"train_loss={avg_tr:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if global_opt_step % eval_every == 0 or global_opt_step == total_opt_steps:
                val_loss = evaluate_val_loss(model, val_encoded, input_device)
                is_best = val_loss < best_val_loss
                entry = {
                    "epoch": epoch,
                    "opt_step": global_opt_step,
                    "train_loss": round(avg_tr, 5),
                    "val_loss": round(val_loss, 5),
                    "is_best": is_best,
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                }
                history.append(entry)
                print(
                    f"  >> EVAL step={global_opt_step}: val_loss={val_loss:.4f} "
                    f"(best={min(best_val_loss, val_loss):.4f}) saved={is_best}",
                    flush=True,
                )
                if is_best and not smoke:
                    best_val_loss = val_loss
                    model.save_pretrained(out_dir)
                    tokenizer.save_pretrained(out_dir)
                    (out_dir / "train_metrics.json").write_text(
                        json.dumps(
                            {
                                "model": args.model,
                                "best_val_loss": round(best_val_loss, 5),
                                "total_opt_steps": global_opt_step,
                                "history": history,
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )

    summary = {
        "model": args.model,
        "best_val_loss": round(best_val_loss, 5),
        "total_opt_steps": global_opt_step,
        "total_time_s": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
    if not smoke:
        (out_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gemma-4-E4B-it 4-bit QLoRA on ShlokaBench (Kaggle 2x T4).")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--hf-repo", default="task12beast/shlokabench-data")
    parser.add_argument("--train-file", default="train/sft_train_1800.jsonl")
    parser.add_argument("--val-file", default="train/sft_val_200.jsonl")
    parser.add_argument("--local-train", default="", help="Optional local train JSONL override.")
    parser.add_argument("--local-val", default="", help="Optional local val JSONL override.")
    parser.add_argument("--hf-revision", default="main")
    parser.add_argument("--output-dir", default="/kaggle/working/gemma4_shlokabench_lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1280)
    parser.add_argument("--eval-every", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-hf-repo", default="", help="Optional private HF repo to upload finished adapter.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2 train + 2 val smoke steps and exit.")
    args = parser.parse_args()

    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.smoke_test:
        _run_smoke_test(args)
        return

    train_path = (
        Path(args.local_train)
        if args.local_train
        else resolve_data_path(None, args.hf_repo, args.train_file, args.hf_revision)
    )
    val_path = (
        Path(args.local_val)
        if args.local_val
        else resolve_data_path(None, args.hf_repo, args.val_file, args.hf_revision)
    )

    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)
    model, tokenizer = load_gemma4_qlora(args.model)

    train_encoded = [encode_sft_example(tokenizer, r["messages"], max_length=args.max_length) for r in train_rows]
    val_encoded = [encode_sft_example(tokenizer, r["messages"], max_length=args.max_length) for r in val_rows]

    avg_tr_tok = sum(len(x["input_ids"]) for x in train_encoded) / len(train_encoded)
    avg_ans_tok = sum(sum(1 for t in x["labels"] if t != -100) for x in train_encoded) / len(train_encoded)
    print(
        f"Encoded train={len(train_encoded)} (avg_len={avg_tr_tok:.1f}, avg_ans_tok={avg_ans_tok:.1f}) | "
        f"val={len(val_encoded)}",
        flush=True,
    )

    summary = _train_loop(model, tokenizer, train_encoded, val_encoded, args)
    print(f"Training complete: {json.dumps({k: v for k, v in summary.items() if k != 'history'})}", flush=True)

    if args.push_hf_repo:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import HfApi

        token = get_env_var("HF_TOKEN")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_hf_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_hf_repo,
            repo_type="model",
            commit_message="Upload Gemma-4-E4B-it ShlokaBench QLoRA adapter",
        )
        print(f"Uploaded best adapter -> https://huggingface.co/{args.push_hf_repo}", flush=True)


if __name__ == "__main__":
    main()
