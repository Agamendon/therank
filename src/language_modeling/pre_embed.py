"""
Pre-embed Tevatron/wikipedia-nq-corpus with jina-embeddings-v3.

Saves sharded output to data-embedded/:
  embeddings_shard_{i:04d}.npy  float16, shape [shard_size, 1024]
  docids_shard_{i:04d}.npy      object array of docid strings
  metadata.json                 total docs, shard count, embedding dim
"""
import argparse
import json
import os

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="data-embedded")
    parser.add_argument("--model_name_or_path", type=str, default="jinaai/jina-embeddings-v3")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument(
        "--shard_size",
        type=int,
        default=500_000,
        help="Number of embeddings per output shard",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Max tokens per passage (jina-v3 supports up to 8192)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32"],
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="train",
        help="Dataset split to embed",
    )
    return parser.parse_args()


def flush_shard(output_dir, shard_idx, embeddings, docids, dtype):
    emb_array = np.array(embeddings, dtype=dtype)
    doc_array = np.array(docids, dtype=object)
    np.save(os.path.join(output_dir, f"embeddings_shard_{shard_idx:04d}.npy"), emb_array)
    np.save(os.path.join(output_dir, f"docids_shard_{shard_idx:04d}.npy"), doc_array)
    return emb_array.shape


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading {args.model_name_or_path} ...")
    model = SentenceTransformer(
        args.model_name_or_path,
        trust_remote_code=True,
        model_kwargs={"device_map": "auto"},
    )
    model.max_seq_length = args.max_length

    print("Loading Tevatron/wikipedia-nq-corpus ...")
    dataset = load_dataset("Tevatron/wikipedia-nq-corpus", split=args.dataset_split)
    total_docs = len(dataset)
    print(f"  {total_docs:,} documents")

    dtype = np.float16 if args.dtype == "float16" else np.float32

    shard_idx = 0
    shard_embeddings = []
    shard_docids = []
    total_saved = 0
    embedding_dim = None

    texts_batch = []
    docids_batch = []

    def encode_and_accumulate(texts, docids):
        nonlocal shard_idx, shard_embeddings, shard_docids, total_saved, embedding_dim
        vecs = model.encode(
            texts,
            task="retrieval.passage",
            batch_size=args.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        if embedding_dim is None:
            embedding_dim = vecs.shape[1]

        for vec, doc_id in zip(vecs, docids):
            shard_embeddings.append(vec)
            shard_docids.append(doc_id)
            if len(shard_embeddings) == args.shard_size:
                shape = flush_shard(args.output_dir, shard_idx, shard_embeddings, shard_docids, dtype)
                total_saved += shape[0]
                print(f"  Saved shard {shard_idx:04d} — {total_saved:,} docs total")
                shard_idx += 1
                shard_embeddings = []
                shard_docids = []

    with tqdm(total=total_docs, desc="Embedding", unit="doc") as pbar:
        for row in dataset:
            texts_batch.append(row["text"])
            docids_batch.append(row["docid"])

            if len(texts_batch) == args.batch_size:
                encode_and_accumulate(texts_batch, docids_batch)
                pbar.update(len(texts_batch))
                texts_batch = []
                docids_batch = []

        # Flush remaining
        if texts_batch:
            encode_and_accumulate(texts_batch, docids_batch)
            pbar.update(len(texts_batch))

    # Flush last partial shard
    if shard_embeddings:
        shape = flush_shard(args.output_dir, shard_idx, shard_embeddings, shard_docids, dtype)
        total_saved += shape[0]
        shard_idx += 1

    metadata = {
        "total_docs": total_saved,
        "num_shards": shard_idx,
        "shard_size": args.shard_size,
        "embedding_dim": embedding_dim,
        "dtype": args.dtype,
        "model": args.model_name_or_path,
        "dataset": "Tevatron/wikipedia-nq-corpus",
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone. {total_saved:,} embeddings across {shard_idx} shards → {args.output_dir}/")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
