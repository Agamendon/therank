import argparse
import json
import logging
import math
import os
import pickle

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_IGNORE_GLOBS"] = "*.pth"

import datasets
import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
import transformers
from transformers import AutoTokenizer, SchedulerType, get_scheduler
from tokenizers import AddedToken

from src.model.xQwen import XQwen3ForCausalLM, XQwen3Config
from src.language_modeling.utils import get_nll_loss, save_with_accelerate, XRAG_TOKEN

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain xQwen3 projector on embedded corpus")

    # Data
    parser.add_argument("--embeddings_dir", type=str, default="data-embedded")
    parser.add_argument("--dataset_name", type=str, default="Tevatron/wikipedia-nq-corpus")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--max_train_samples", type=int, default=None)

    # Model
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--use_fast_tokenizer", type=eval, default=True)
    parser.add_argument("--use_flash_attn", type=eval, default=False)
    parser.add_argument("--projector_type", type=str, default="mlp2x_gelu")

    # Sequence length
    parser.add_argument("--max_seq_length", type=int, default=512)

    # Optimizer / scheduler
    parser.add_argument("--per_device_train_batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=int, default=1)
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
    parser.add_argument("--gradient_checkpointing", type=eval, default=False)

    # Logging / checkpointing
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--project_name", type=str, default="xqwen3-projector")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--exp_note", type=str, default=None)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--checkpointing_steps", type=str, default=None, help="Save every N steps, or 'epoch'")
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


class EmbeddedCorpusDataset(Dataset):
    """HuggingFace corpus dataset backed by pre-computed .npy embedding shards."""

    def __init__(self, hf_dataset, embeddings_dir, max_samples=None):
        with open(os.path.join(embeddings_dir, "metadata.json")) as f:
            meta = json.load(f)

        self.shard_size = meta["shard_size"]
        # Memory-map each shard — reads only the requested rows from disk
        self.emb_shards = [
            np.load(os.path.join(embeddings_dir, f"embeddings_shard_{i:04d}.npy"), mmap_mode="r")
            for i in range(meta["num_shards"])
        ]

        self.dataset = hf_dataset
        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(hf_dataset))))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        row = self.dataset[idx]
        shard_idx = idx // self.shard_size
        local_idx = idx % self.shard_size
        # .copy() required: mmap arrays can't be converted directly to torch tensors
        embedding = torch.from_numpy(self.emb_shards[shard_idx][local_idx].copy()).float()
        return {"title": row["title"], "text": row["text"], "embedding": embedding}


def collator(samples, tokenizer, xrag_token_id, max_seq_length):
    """Tokenize passages, prepend xRAG token, left-pad to batch max length."""
    input_ids_list = []
    labels_list = []
    embeddings = []

    for s in samples:
        text_ids = tokenizer.encode(
            f"{s['title']}\n\n{s['text']}",
            add_special_tokens=False,
        )
        # reserve one position for the xRAG token
        text_ids = text_ids[: max_seq_length - 1]
        input_ids_list.append(torch.tensor([xrag_token_id] + text_ids))
        labels_list.append(torch.tensor([-100] + text_ids))  # don't predict xRAG position
        embeddings.append(s["embedding"])

    max_len = max(t.shape[0] for t in input_ids_list)

    def pad_left(seqs, pad_val):
        out = torch.full((len(seqs), max_len), pad_val, dtype=seqs[0].dtype)
        for i, s in enumerate(seqs):
            out[i, max_len - s.shape[0] :] = s
        return out

    input_ids = pad_left(input_ids_list, tokenizer.pad_token_id)
    labels = pad_left(labels_list, -100)

    return {
        "xrag_input_ids": input_ids,
        "xrag_labels": labels,
        "xrag_attention_mask": (input_ids != tokenizer.pad_token_id).long(),
        "retrieval_embeds": torch.stack(embeddings),
    }


@torch.no_grad()
def validate(model, dataloader, accelerator, vocab_size):
    model.eval()
    losses = []
    for batch in dataloader:
        outputs = model(
            input_ids=batch["xrag_input_ids"],
            attention_mask=batch["xrag_attention_mask"],
            retrieval_embeds=batch["retrieval_embeds"],
        )
        losses.append(get_nll_loss(batch["xrag_labels"], outputs.logits, vocab_size).item())
    model.train()
    if accelerator.use_distributed and accelerator.num_processes > 1:
        all_losses = [None] * accelerator.num_processes
        dist.all_gather_object(all_losses, losses)
        losses = [x for rank in all_losses for x in rank]
    return torch.exp(torch.tensor(sum(losses) / len(losses))).item()


def main():
    args = parse_args()
    set_seed(args.seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="wandb",
    )
    accelerator.init_trackers(
        project_name=args.project_name,
        config=vars(args),
        init_kwargs={"wandb": {"name": args.exp_name, "notes": args.exp_note, "save_code": True}},
    )
    accelerator.print(json.dumps(vars(args), indent=4))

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

    # Read embedding dim from pre-embed metadata
    with open(os.path.join(args.embeddings_dir, "metadata.json")) as f:
        embed_meta = json.load(f)
    retriever_hidden_size = embed_meta["embedding_dim"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=args.use_fast_tokenizer)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})

    config = XQwen3Config.from_pretrained(
        args.model_name_or_path,
        retriever_hidden_size=retriever_hidden_size,
        projector_type=args.projector_type,
    )
    model = XQwen3ForCausalLM.from_pretrained(
        args.model_name_or_path,
        config=config,
        attn_implementation="flash_attention_2" if args.use_flash_attn else "eager",
        torch_dtype=torch.bfloat16 if accelerator.mixed_precision == "bf16" else "auto",
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    num_added = tokenizer.add_tokens([AddedToken(XRAG_TOKEN, lstrip=False, rstrip=False)])
    xrag_token_id = tokenizer.convert_tokens_to_ids(XRAG_TOKEN)
    model.set_xrag_token_id(xrag_token_id)
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))
    vocab_size = len(tokenizer)

    # Freeze LLM — only the projector is trained
    for n, p in model.named_parameters():
        p.requires_grad = "projector" in n

    logger.info(f"Loading dataset {args.dataset_name} ...")
    hf_dataset = load_dataset(args.dataset_name, split=args.dataset_split)
    train_dataset = EmbeddedCorpusDataset(hf_dataset, args.embeddings_dir, args.max_train_samples)

    collate_fn = lambda samples: collator(samples, tokenizer, xrag_token_id, args.max_seq_length)

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.per_device_train_batch_size,
        num_workers=4,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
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
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("***** Running projector pretraining *****")
    logger.info(f"  Dataset            = {args.dataset_name}")
    logger.info(f"  Num examples       = {len(train_dataset)}")
    logger.info(f"  Num epochs         = {args.num_train_epochs}")
    logger.info(f"  Batch size / device = {args.per_device_train_batch_size}")
    logger.info(f"  Total batch size   = {total_batch_size}")
    logger.info(f"  Grad accum steps   = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optim steps  = {args.max_train_steps}")
    logger.info(f"  Trainable params   = {trainable / 1e6:.2f} M")

    completed_steps = 0
    total_loss = 0.0
    logging_interval_loss = 0.0
    save_one_sample = True

    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)

    for epoch in range(args.num_train_epochs):
        model.train()
        for batch in train_dataloader:
            if save_one_sample and accelerator.is_local_main_process:
                pickle.dump(batch, open(os.path.join(os.path.dirname(args.output_dir), "sample_data.pkl"), "wb"))
                accelerator.print("=" * 40, "sample batch", "=" * 40)
                accelerator.print(tokenizer.decode(batch["xrag_input_ids"][0]))
                accelerator.print(f"  embedding shape: {batch['retrieval_embeds'].shape}")
                accelerator.print("=" * 40)
                save_one_sample = False

            with accelerator.accumulate(model):
                outputs = model(
                    input_ids=batch["xrag_input_ids"],
                    attention_mask=batch["xrag_attention_mask"],
                    retrieval_embeds=batch["retrieval_embeds"],
                )
                loss = get_nll_loss(
                    labels=batch["xrag_labels"],
                    logits=outputs.logits,
                    vocab_size=vocab_size,
                )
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
                    accelerator.log(
                        {
                            "learning_rate": lr_scheduler.get_last_lr()[0],
                            "train_loss": avg_loss,
                            "rolling_loss": total_loss / completed_steps,
                        },
                        step=completed_steps,
                    )
                    logging_interval_loss = 0.0

                if isinstance(checkpointing_steps, int) and completed_steps % checkpointing_steps == 0:
                    save_with_accelerate(
                        accelerator, model, tokenizer,
                        os.path.join(args.output_dir, f"step_{completed_steps}"),
                        save_projector_only=True,
                    )

                if completed_steps >= args.max_train_steps:
                    break

        if args.checkpointing_steps == "epoch":
            save_with_accelerate(
                accelerator, model, tokenizer,
                os.path.join(args.output_dir, f"epoch_{epoch}"),
                save_projector_only=True,
            )

    accelerator.end_training()
    # Save full model at the end so it's ready for inference without recombining
    save_with_accelerate(
        accelerator, model, tokenizer,
        os.path.join(args.output_dir, "last"),
        save_projector_only=False,
    )


if __name__ == "__main__":
    main()
