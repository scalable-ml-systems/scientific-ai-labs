"""Run one in-memory CUDA update from the saved CYP2C19 abundance head."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_DIR = PROJECT_ROOT / "outputs/esm2_cyp2c19_full"
ABUNDANCE_DIR = PROJECT_ROOT / "outputs/cyp2c19_abundance"
VALIDATED_CSV = PROJECT_ROOT / "data/processed/cyp2c19_validated_missense.csv"
SPLIT_CSV = ABUNDANCE_DIR / "position_split.csv"
HEAD_CHECKPOINT = (
    ABUNDANCE_DIR / "mlflow_frozen_head_20ep" / "best_abundance_predictor.pt"
)
BATCH_SIZE = 4
PREDICTION_ATOL = 1e-3


def load_training_batch():
    manifest_path = EMBEDDING_DIR / "cyp2c19_embedding_manifest.json"
    embeddings_path = EMBEDDING_DIR / "cyp2c19_esm2_embeddings.npy"
    metadata_path = EMBEDDING_DIR / "cyp2c19_embedding_metadata.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for path, expected_hash in (
        (VALIDATED_CSV, manifest["validated_csv_sha256"]),
        (metadata_path, manifest["artifact_sha256"][metadata_path.name]),
        (embeddings_path, manifest["artifact_sha256"][embeddings_path.name]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Release 1 checksum mismatch: {path}")

    split = pd.read_csv(SPLIT_CSV, usecols=["split", "embedding_row", "variant_id"])
    batch = split.loc[split["split"].eq("train")].head(BATCH_SIZE)
    if len(batch) != BATCH_SIZE:
        raise ValueError(f"Need {BATCH_SIZE} training variants for the smoke test")
    rows = batch["embedding_row"].to_numpy(dtype=np.int64)

    metadata = pd.read_csv(metadata_path)
    sequences = pd.read_csv(
        VALIDATED_CSV, usecols=["accession", "variant_protein_sequence"]
    )
    embedding_matrix = np.load(embeddings_path, allow_pickle=False)
    if embedding_matrix.shape != (len(metadata), 320) or len(sequences) != len(metadata):
        raise ValueError("Expected aligned sequence, metadata, and 320-feature rows")
    if (rows < 0).any() or (rows >= len(metadata)).any() or len(set(rows)) != BATCH_SIZE:
        raise ValueError("Training batch has invalid or duplicate embedding rows")

    batch_metadata = metadata.iloc[rows]
    batch_sequences = sequences.iloc[rows]
    ids = batch["variant_id"].tolist()
    if (
        batch_metadata["embedding_row"].tolist() != rows.tolist()
        or batch_metadata["variant_id"].tolist() != ids
        or batch_sequences["accession"].tolist() != ids
    ):
        raise ValueError("Training sequences and saved embeddings do not match by variant ID")

    return (
        manifest,
        ids,
        batch_sequences["variant_protein_sequence"].tolist(),
        torch.from_numpy(embedding_matrix[rows]).float(),
        torch.from_numpy(
            batch_metadata["experimental_abundance_score"].to_numpy(dtype=np.float32)
        ),
    )


def check_gradients(parameters, label: str) -> None:
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients or not all(torch.isfinite(grad).all().item() for grad in gradients):
        raise RuntimeError(f"{label}: missing gradients or non-finite gradients")
    if not any(torch.count_nonzero(grad).item() for grad in gradients):
        raise RuntimeError(f"{label}: all gradients were zero")
    print(f"{label} gradients: PASS")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Run this smoke test on your GPU host.")
    device = torch.device("cuda")
    torch.manual_seed(42)
    print(f"GPU: {torch.cuda.get_device_name(device)}")

    manifest, ids, sequences, cached_embeddings, targets = load_training_batch()
    checkpoint = torch.load(HEAD_CHECKPOINT, map_location="cpu", weights_only=True)
    print(f"Starting head: epoch {checkpoint['epoch']}")
    print(f"Training variants in this batch: {', '.join(ids)}")

    model_id = manifest["model_id"]
    revision = manifest["model_and_tokenizer_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    esm2 = AutoModel.from_pretrained(
        model_id, revision=revision, add_pooling_layer=False
    ).to(device=device, dtype=torch.float32)

    # eval() keeps dropout off. requires_grad controls which weights can learn.
    esm2.eval()
    esm2.requires_grad_(False)
    final_block = esm2.encoder.layer[-1]
    final_block.requires_grad_(True)

    regression_head = nn.Linear(320, 1)
    regression_head.load_state_dict(checkpoint["model_state_dict"])
    regression_head.to(device)
    feature_mean = checkpoint["feature_mean"].to(device)
    feature_scale = checkpoint["feature_scale"].to(device)
    targets = targets.to(device)

    tokenized = tokenizer(
        sequences, padding=True, truncation=False, return_tensors="pt",
        return_special_tokens_mask=True,
    ).to(device)
    residue_mask = tokenized["attention_mask"].bool() & ~tokenized["special_tokens_mask"].bool()
    residue_counts = residue_mask.sum(dim=1)
    if residue_counts.tolist() != [len(sequence) for sequence in sequences]:
        raise ValueError("Tokenized residue counts do not match sequence lengths")

    def predict_from_embeddings(embeddings):
        standardized = (embeddings - feature_mean) / feature_scale
        return regression_head(standardized).squeeze(-1)

    final_block_params = list(final_block.parameters())
    head_params = list(regression_head.parameters())
    frozen_params = [parameter for parameter in esm2.parameters() if not parameter.requires_grad]
    optimizer = torch.optim.Adam([
        {"params": final_block_params, "lr": 1e-5},
        {"params": head_params, "lr": 1e-4},
    ])

    optimizer.zero_grad(set_to_none=True)
    hidden = esm2(
        input_ids=tokenized["input_ids"], attention_mask=tokenized["attention_mask"]
    ).last_hidden_state
    pooled = (hidden * residue_mask.unsqueeze(-1)).sum(dim=1) / residue_counts.unsqueeze(-1)
    predictions = predict_from_embeddings(pooled)

    # Before learning, the live encoder path should reproduce the cached path.
    with torch.no_grad():
        cached_predictions = predict_from_embeddings(cached_embeddings.to(device))
        max_gap = (predictions - cached_predictions).abs().max().item()
        print(f"Live vs. cached prediction max difference: {max_gap:.6g}")
        torch.testing.assert_close(predictions, cached_predictions, rtol=0, atol=PREDICTION_ATOL)
    print("Starting prediction parity: PASS")

    loss = nn.functional.l1_loss(predictions, targets)
    if not torch.isfinite(loss).item():
        raise RuntimeError("Training batch loss is not finite")
    print(f"Training batch MAE before update: {loss.item():.6f}")
    loss.backward()
    check_gradients(final_block_params, "Final ESM-2 block")
    check_gradients(head_params, "Prediction head")
    if any(parameter.grad is not None for parameter in frozen_params):
        raise RuntimeError("A frozen ESM-2 parameter received a gradient")

    before_final = [parameter.detach().clone() for parameter in final_block_params]
    before_head = [parameter.detach().clone() for parameter in head_params]
    before_frozen = [parameter.detach().clone() for parameter in frozen_params]
    optimizer.step()

    if all(torch.equal(old, new) for old, new in zip(before_final, final_block_params)):
        raise RuntimeError("Optimizer did not change any final-block weights")
    if all(torch.equal(old, new) for old, new in zip(before_head, head_params)):
        raise RuntimeError("Optimizer did not change any prediction-head weights")
    if any(not torch.equal(old, new) for old, new in zip(before_frozen, frozen_params)):
        raise RuntimeError("Optimizer changed a frozen ESM-2 weight")

    print("Optimizer update changed the last block and the head: PASS")
    print("All frozen weights unchanged: PASS")
    print("Fine-tuning smoke test: PASS (one batch; no checkpoint written)")


if __name__ == "__main__":
    main()

