import argparse
import logging
import math
import os
import pickle
import json
import random

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_IGNORE_GLOBS"] = "*.pth"

import datasets
import torch
import torch.distributed as dist
from functools import partial
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import transformers
from transformers import AutoTokenizer, SchedulerType, get_scheduler
from tokenizers import AddedToken

from src.model.xQwen import XQwen3ForCausalLM, XQwen3Config
from src.language_modeling.utils import (
    get_nll_loss,
    get_kl_loss,
    save_with_accelerate,
    XRAG_TOKEN,
    get_retrieval_embeds,
)
from src.language_modeling.preprocessing import (
    encode_with_chat_format_pretrain,
    encode_with_chat_format_finetune,
)

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train xQwen3 with retrieval-augmented generation")

    # Data
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--dev_file", type=str, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument(
        "--exclude_dataset_type",
        nargs="+",
        default=None,
        help="Task types to exclude from finetune data",
    )

    # Model
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--use_fast_tokenizer", type=eval, default=True)
    parser.add_argument(
        "--use_flash_attn",
        type=eval,
        default=False,
        help="Use flash attention 2 (requires flash-attn package)",
    )
    parser.add_argument(
        "--projector_type",
        type=str,
        default="mlp2x_gelu",
        help="Projector architecture, e.g. mlp2x_gelu",
    )

    # Retriever
    parser.add_argument("--retriever_name_or_path", type=str, default=None)
    parser.add_argument(
        "--retriever_hidden_size",
        type=int,
        default=1024,
        help="Output embedding dim of the retriever",
    )
    parser.add_argument(
        "--retrieval_context_length",
        type=int,
        default=180,
        help="Max tokens for retriever encoder",
    )

    # Training task
    parser.add_argument("--task_type", type=str, choices=["pretrain", "finetune"], default="finetune")
    parser.add_argument("--use_rag_tuning", type=eval, default=True)
    parser.add_argument(
        "--update_projector_only",
        type=eval,
        default=False,
        help="Freeze the LLM and only train the projector",
    )

    # Loss coefficients
    parser.add_argument("--alpha_nll", type=float, default=1.0)
    parser.add_argument("--alpha_kl", type=float, default=0.0)
    parser.add_argument("--kl_temperature", type=float, default=1.0)
    parser.add_argument("--distill_topk", type=int, default=None)

    # Sequence length
    parser.add_argument("--max_seq_length", type=int, default=2048)

    # Optimizer / scheduler
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="cosine",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--gradient_checkpointing",
        type=eval,
        default=False,
    )

    # Logging / checkpointing
    parser.add_argument("--output_dir", type=str, default=None, help="Fallback output dir if not using wandb")
    parser.add_argument("--project_name", type=str, default="xqwen3")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--exp_note", type=str, default=None)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default=None,
        help="Save every N steps, or 'epoch'",
    )
    parser.add_argument("--seed", type=int, default=42)

    # Data preprocessing
    parser.add_argument("--preprocessing_num_workers", type=int, default=4)
    parser.add_argument("--overwrite_cache", type=eval, default=False)

    return parser.parse_args()


def collator(
    samples,
    llm_tokenizer,
    retriever_tokenizer=None,
    retrieval_context_length=180,
):
    def padding(input_ids, labels=None, padding_side="right"):
        def _padding(ids, padding_value, padding_side="right"):
            if padding_side == "right":
                return torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=padding_value)
            else:
                flipped = [torch.flip(x, dims=[0]) for x in ids]
                return torch.flip(
                    torch.nn.utils.rnn.pad_sequence(flipped, batch_first=True, padding_value=padding_value),
                    dims=[1],
                )

        input_ids = _padding(input_ids, padding_value=llm_tokenizer.pad_token_id, padding_side=padding_side)
        attention_mask = (input_ids != llm_tokenizer.pad_token_id).long()
        if labels is not None:
            labels = _padding(labels, padding_value=-100, padding_side=padding_side)
        return input_ids, attention_mask, labels

    xrag_input_ids, xrag_attention_mask, xrag_labels = padding(
        input_ids=[x["xrag_input_ids"] for x in samples],
        labels=[x["xrag_labels"] for x in samples] if "xrag_labels" in samples[0] else None,
        padding_side=llm_tokenizer.padding_side,
    )

    ret = {
        "xrag_input_ids": xrag_input_ids,
        "xrag_attention_mask": xrag_attention_mask,
        "xrag_labels": xrag_labels,
    }

    if "retriever_input_text" in samples[0]:
        retriever_input_text = [x for s in samples for x in s["retriever_input_text"]]
        tokenized = retriever_tokenizer(
            retriever_input_text,
            max_length=retrieval_context_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        ret["retriever_input_ids"] = tokenized["input_ids"]
        ret["retriever_attention_mask"] = tokenized["attention_mask"]

    if "input_ids" in samples[0]:
        input_ids, attention_mask, labels = padding(
            input_ids=[x["input_ids"] for x in samples],
            labels=[x["labels"] for x in samples],
            padding_side=llm_tokenizer.padding_side,
        )
        ret["input_ids"] = input_ids
        ret["attention_mask"] = attention_mask
        ret["labels"] = labels

    return ret


@torch.no_grad()
def validate_during_pretrain(model, dataloader, accelerator, vocab_size, retriever):
    model.eval()
    total_loss = []
    for batch in dataloader:
        retrieval_embeds = get_retrieval_embeds(
            model=retriever,
            input_ids=batch["retriever_input_ids"],
            attention_mask=batch["retriever_attention_mask"],
        )
        outputs = model(
            input_ids=batch["xrag_input_ids"],
            attention_mask=batch["xrag_attention_mask"],
            retrieval_embeds=retrieval_embeds,
        )
        nll_loss = get_nll_loss(
            labels=batch["xrag_labels"],
            logits=outputs.logits,
            vocab_size=vocab_size,
        )
        total_loss.append(nll_loss.item())
    model.train()
    if accelerator.use_distributed and accelerator.num_processes > 1:
        all_ranks = [None] * accelerator.num_processes
        dist.all_gather_object(all_ranks, total_loss)
        total_loss = [x for rank in all_ranks for x in rank]
    return torch.exp(torch.tensor(sum(total_loss) / len(total_loss)))


def main():
    args = parse_args()
    set_seed(args.seed)

    # Load retriever before accelerator init
    retriever = None
    retriever_tokenizer = None
    retriever_hidden_size = args.retriever_hidden_size if args.retriever_name_or_path else -1

    if args.retriever_name_or_path is not None:
        from transformers import AutoModel
        retriever = AutoModel.from_pretrained(args.retriever_name_or_path, torch_dtype=torch.bfloat16)
        retriever_tokenizer = AutoTokenizer.from_pretrained(args.retriever_name_or_path)
        retriever.eval()

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="wandb",
    )
    accelerator.init_trackers(
        project_name=args.project_name,
        config=vars(args),
        init_kwargs={
            "wandb": {
                "name": args.exp_name,
                "notes": args.exp_note,
                "save_code": True,
            }
        },
    )
    accelerator.print(json.dumps(vars(args), indent=4))

    # Resolve output dir from wandb run or fallback
    checkpoint_dir = [args.output_dir]
    if accelerator.is_local_main_process:
        try:
            wandb_tracker = accelerator.get_tracker("wandb")
            checkpoint_dir = [os.path.join(wandb_tracker.run.dir, "checkpoint")]
        except Exception:
            pass
    if accelerator.use_distributed:
        dist.broadcast_object_list(checkpoint_dir, src=0)
    args.output_dir = checkpoint_dir[0]
    assert args.output_dir is not None, "Provide --output_dir or configure wandb"

    if retriever is not None:
        retriever = retriever.to(accelerator.device)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=True)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Load datasets
    data_files = {"train": args.train_file}
    if args.dev_file is not None:
        data_files["dev"] = args.dev_file
    raw_datasets = load_dataset("json", data_files=data_files)

    if args.max_train_samples and len(raw_datasets["train"]) > args.max_train_samples:
        indices = random.sample(range(len(raw_datasets["train"])), args.max_train_samples)
        raw_datasets["train"] = raw_datasets["train"].select(indices)

    if args.exclude_dataset_type:
        for d_type in args.exclude_dataset_type:
            raw_datasets["train"] = raw_datasets["train"].filter(
                lambda ex: ex["task_type"] != d_type
            )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=args.use_fast_tokenizer,
    )
    tokenizer.padding_side = "left"

    # Qwen tokenizer has no pad token by default
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})

    config = XQwen3Config.from_pretrained(
        args.model_name_or_path,
        retriever_hidden_size=retriever_hidden_size,
        projector_type=args.projector_type,
    )
    attn_impl = "flash_attention_2" if args.use_flash_attn else "eager"
    model = XQwen3ForCausalLM.from_pretrained(
        args.model_name_or_path,
        config=config,
        attn_implementation=attn_impl,
        torch_dtype=torch.bfloat16 if accelerator.mixed_precision == "bf16" else "auto",
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Add xRAG placeholder token
    num_added = tokenizer.add_tokens([AddedToken(XRAG_TOKEN, lstrip=False, rstrip=False)])
    xrag_token_id = tokenizer.convert_tokens_to_ids(XRAG_TOKEN)
    model.set_xrag_token_id(xrag_token_id)
    if num_added > 0 or tokenizer.pad_token is not None:
        model.resize_token_embeddings(len(tokenizer))
    vocab_size = len(tokenizer)

    # Preprocessing
    retrieval_embed_length = 0  # not using ColBERT multi-vector
    use_retriever_embed = retriever is not None

    if args.task_type == "finetune":
        encode_function = partial(
            encode_with_chat_format_finetune,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            retrieval_embed_length=retrieval_embed_length,
            use_rag_tuning=args.use_rag_tuning,
            use_retriever_embed=use_retriever_embed,
            retriever_tokenizer=retriever_tokenizer,
            chat_format="qwen",
        )
    else:
        encode_function = partial(
            encode_with_chat_format_pretrain,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            retrieval_embed_length=retrieval_embed_length,
            chat_format="qwen",
        )

    with accelerator.main_process_first():
        original_columns = raw_datasets["train"].column_names
        keep_columns = {"input_ids", "labels", "attention_mask", "xrag_input_ids", "xrag_labels", "xrag_attention_mask", "retriever_input_text"}
        lm_datasets = raw_datasets.map(
            encode_function,
            batched=False,
            num_proc=args.preprocessing_num_workers,
            load_from_cache_file=not args.overwrite_cache,
            remove_columns=[c for c in original_columns if c not in keep_columns],
            desc=f"Tokenizing on rank {accelerator.local_process_index}",
        )
        lm_datasets.set_format(type="pt")

        if args.task_type == "finetune":
            lm_datasets["train"] = lm_datasets["train"].filter(
                lambda ex: (ex["labels"] != -100).any()
            )
            if args.alpha_kl and args.alpha_kl > 0.0:
                lm_datasets["train"] = lm_datasets["train"].filter(
                    lambda ex: (ex["labels"] != -100).sum() == (ex["xrag_labels"] != -100).sum()
                )

    train_dataset = lm_datasets["train"]
    dev_dataset = lm_datasets.get("dev") if args.dev_file else None

    collate_fn = partial(
        collator,
        llm_tokenizer=tokenizer,
        retriever_tokenizer=retriever_tokenizer,
        retrieval_context_length=args.retrieval_context_length,
    )

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.per_device_train_batch_size,
    )
    dev_dataloader = None
    if dev_dataset is not None:
        dev_dataloader = DataLoader(
            dev_dataset,
            shuffle=False,
            collate_fn=collate_fn,
            batch_size=args.per_device_train_batch_size,
        )

    if args.update_projector_only:
        for n, p in model.named_parameters():
            p.requires_grad = "projector" in n
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.learning_rate,
        )
    else:
        no_decay = ["bias", "layer_norm.weight"]
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
                {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
            ],
            lr=args.learning_rate,
        )

    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    num_training_steps_for_scheduler = (
        args.max_train_steps if overrode_max_train_steps else args.max_train_steps * accelerator.num_processes
    )
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_training_steps=num_training_steps_for_scheduler,
        num_warmup_steps=int(num_training_steps_for_scheduler * args.warmup_ratio),
    )

    if dev_dataloader is not None:
        model, optimizer, train_dataloader, lr_scheduler, dev_dataloader = accelerator.prepare(
            model, optimizer, train_dataloader, lr_scheduler, dev_dataloader
        )
    else:
        model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, lr_scheduler
        )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    total_batch_size = (
        args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    )
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total batch size = {total_batch_size}")
    logger.info(f"  Gradient accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    logger.info(f"  Max sequence length = {args.max_seq_length}")
    logger.info(
        f"  Trainable parameters = {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} M"
    )

    completed_steps = 0
    logging_interval_loss = 0.0
    logging_interval_kl_loss = 0.0
    logging_interval_nll_loss = 0.0
    total_loss = 0.0
    total_kl_loss = 0.0
    total_nll_loss = 0.0

    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    save_one_sample = True

    for epoch in range(args.num_train_epochs):
        model.train()
        for batch in train_dataloader:
            if save_one_sample and accelerator.is_local_main_process:
                pickle.dump(
                    batch,
                    open(os.path.join(os.path.dirname(args.output_dir), "sample_data.pkl"), "wb"),
                )
                accelerator.print("=" * 40, "sample batch", "=" * 40)
                accelerator.print(tokenizer.decode(batch["xrag_input_ids"][0]))
                for tok_id, lbl, attn in zip(
                    batch["xrag_input_ids"][0], batch["xrag_labels"][0], batch["xrag_attention_mask"][0]
                ):
                    accelerator.print(
                        f"{tokenizer.convert_ids_to_tokens([tok_id])[0]}({lbl.item()})({attn})",
                        end=" ",
                    )
                accelerator.print("\n" + "=" * 40)
                save_one_sample = False

            with accelerator.accumulate(model):
                retrieval_kwargs = {}
                if retriever is not None:
                    retrieval_kwargs["retrieval_embeds"] = get_retrieval_embeds(
                        model=retriever,
                        input_ids=batch["retriever_input_ids"],
                        attention_mask=batch["retriever_attention_mask"],
                    )

                outputs = model(
                    input_ids=batch["xrag_input_ids"],
                    attention_mask=batch["xrag_attention_mask"],
                    **retrieval_kwargs,
                )

                loss = None

                if args.alpha_nll and args.alpha_nll > 0.0:
                    nll_loss = get_nll_loss(
                        labels=batch["xrag_labels"],
                        logits=outputs.logits,
                        vocab_size=vocab_size,
                    )
                    logging_interval_nll_loss += nll_loss.detach().float()
                    loss = args.alpha_nll * nll_loss

                if args.alpha_kl and args.alpha_kl > 0.0:
                    with torch.no_grad():
                        model.eval()
                        teacher_outputs = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                        )
                        model.train()
                    kl_loss = get_kl_loss(
                        teacher_logits=teacher_outputs.logits,
                        teacher_labels=batch["labels"],
                        student_logits=outputs.logits,
                        student_labels=batch["xrag_labels"],
                        temperature=args.kl_temperature,
                        distill_topk=args.distill_topk,
                    )
                    logging_interval_kl_loss += kl_loss.detach().float()
                    loss = (loss + args.alpha_kl * kl_loss) if loss is not None else args.alpha_kl * kl_loss

                logging_interval_loss += loss.detach().float()
                accelerator.backward(loss)
                if accelerator.sync_gradients and args.clip_grad_norm > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                completed_steps += 1

                if args.logging_steps and completed_steps % args.logging_steps == 0:
                    avg_loss = (
                        accelerator.gather(logging_interval_loss).mean().item()
                        / args.gradient_accumulation_steps
                        / args.logging_steps
                    )
                    total_loss += (
                        accelerator.gather(logging_interval_loss).mean().item()
                        / args.gradient_accumulation_steps
                    )
                    to_log = {
                        "learning_rate": lr_scheduler.get_last_lr()[0],
                        "train_loss": avg_loss,
                        "rolling_loss": total_loss / completed_steps,
                    }
                    if args.alpha_nll and args.alpha_nll > 0.0:
                        total_nll_loss += (
                            accelerator.gather(logging_interval_nll_loss).mean().item()
                            / args.gradient_accumulation_steps
                        )
                        to_log["rolling_nll_loss"] = total_nll_loss / completed_steps
                    if args.alpha_kl and args.alpha_kl > 0.0:
                        total_kl_loss += (
                            accelerator.gather(logging_interval_kl_loss).mean().item()
                            / args.gradient_accumulation_steps
                        )
                        to_log["rolling_kl_loss"] = total_kl_loss / completed_steps

                    accelerator.log(to_log, step=completed_steps)
                    logging_interval_loss = 0.0
                    logging_interval_kl_loss = 0.0
                    logging_interval_nll_loss = 0.0

                if isinstance(checkpointing_steps, int) and completed_steps % checkpointing_steps == 0:
                    ckpt_dir = os.path.join(args.output_dir, f"step_{completed_steps}")
                    save_with_accelerate(
                        accelerator, model, tokenizer, ckpt_dir,
                        save_projector_only=args.update_projector_only,
                    )
                    if dev_dataloader is not None and args.task_type == "pretrain":
                        ppl = validate_during_pretrain(model, dev_dataloader, accelerator, vocab_size, retriever)
                        accelerator.log({"dev_ppl": ppl}, step=completed_steps)

                if completed_steps >= args.max_train_steps:
                    break

        if args.checkpointing_steps == "epoch":
            save_with_accelerate(
                accelerator, model, tokenizer,
                os.path.join(args.output_dir, f"epoch_{epoch}"),
                save_projector_only=args.update_projector_only,
            )

    accelerator.end_training()
    save_with_accelerate(
        accelerator, model, tokenizer,
        os.path.join(args.output_dir, "last"),
        save_projector_only=False,
    )


if __name__ == "__main__":
    main()
