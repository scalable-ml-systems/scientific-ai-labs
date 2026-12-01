import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from scripts.train_abundance_predictor import save_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ABUNDANCE_DIR = PROJECT_ROOT / "outputs/cyp2c19_abundance"
EMBEDDING_DIR = PROJECT_ROOT / "outputs/esm2_cyp2c19_full"
START_CHECKPOINT = (
    ABUNDANCE_DIR / "mlflow_frozen_head_20ep/best_abundance_predictor.pt"
)
BATCH_SIZE = 4
SEED = 42


def load_variant_rows():
    split = pd.read_csv(ABUNDANCE_DIR / "position_split.csv")
    split = split.loc[split["split"].isin(["train", "validation"])]
    metadata = pd.read_csv(
        EMBEDDING_DIR / "cyp2c19_embedding_metadata.csv",
        usecols=["embedding_row", "variant_id", "experimental_abundance_score"],
    )
    sequences = pd.read_csv(
        PROJECT_ROOT / "data/processed/cyp2c19_validated_missense.csv",
        usecols=["accession", "variant_protein_sequence"],
    )
    rows = split.merge(
        metadata, on=["embedding_row", "variant_id"], how="left",
        validate="one_to_one",
    ).merge(
        sequences, left_on="variant_id", right_on="accession", how="left",
        validate="one_to_one",
    )

    required = ["variant_protein_sequence", "experimental_abundance_score"]
    if rows[required].isna().any().any():
        raise ValueError("A training or validation variant is missing its sequence or score")
    return rows


def make_loader(rows, split_name, *, shuffle):
    partition = rows.loc[rows["split"].eq(split_name)]
    examples = list(zip(
        partition["variant_protein_sequence"],
        partition["experimental_abundance_score"],
    ))
    return DataLoader(
        examples,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(SEED),
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["head_only", "last_block"])
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(SEED)

    rows = load_variant_rows()
    train_loader = make_loader(rows, "train", shuffle=True)
    validation_loader = make_loader(rows, "validation", shuffle=False)

    manifest = json.loads(
        (EMBEDDING_DIR / "cyp2c19_embedding_manifest.json").read_text()
    )
    model_id = manifest["model_id"]
    revision = manifest["model_and_tokenizer_revision"]

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    esm2 = AutoModel.from_pretrained(
        model_id, revision=revision, add_pooling_layer=False,
    ).to(device=device, dtype=torch.float32)
    esm2.eval()  # Keep dropout off in both runs. Gradients are controlled below.
    esm2.requires_grad_(False)
    last_block = esm2.encoder.layer[-1]

    checkpoint = torch.load(START_CHECKPOINT, map_location="cpu", weights_only=True)
    head = nn.Linear(320, 1).to(device)
    head.load_state_dict(checkpoint["model_state_dict"])
    feature_mean = checkpoint["feature_mean"].to(device)
    feature_scale = checkpoint["feature_scale"].to(device)

    parameter_groups = [{"params": head.parameters(), "lr": 1e-4}]
    if args.mode == "last_block":
        last_block.requires_grad_(True)
        parameter_groups.append({"params": last_block.parameters(), "lr": 1e-5})
    optimizer = torch.optim.Adam(parameter_groups)

    print(f"{args.mode} | starting head: epoch {checkpoint['epoch']}")
    print(f"Training variants: {len(train_loader.dataset)}")
    print(f"Validation variants: {len(validation_loader.dataset)}")


    def predict(sequences):
        tokens = tokenizer(
            list(sequences),
            padding=True,
            truncation=False,
            return_tensors="pt",
            return_special_tokens_mask=True,
        ).to(device)
        hidden = esm2(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
        ).last_hidden_state

        residue_mask = (
            tokens["attention_mask"].bool() & ~tokens["special_tokens_mask"].bool()
        ).unsqueeze(-1)
        pooled = (hidden * residue_mask).sum(dim=1) / residue_mask.sum(dim=1)
        return head((pooled - feature_mean) / feature_scale).squeeze(-1)

    head.train()
    for step, (sequences, scores) in enumerate(train_loader, start=1):
        scores = scores.to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.l1_loss(predict(sequences), scores)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite training MAE at step {step}")
        loss.backward()
        optimizer.step()

        if step % 100 == 0 or step == len(train_loader):
            print(f"{step}/{len(train_loader)} | batch MAE: {loss.item():.6f}")

    head.eval()
    absolute_error_sum = 0.0
    with torch.no_grad():
        for sequences, scores in validation_loader:
            scores = scores.to(device=device, dtype=torch.float32)
            absolute_error_sum += (predict(sequences) - scores).abs().sum().item()

    validation_mae = absolute_error_sum / len(validation_loader.dataset)

    run_dir = ABUNDANCE_DIR / "fine_tuning_one_epoch"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        {
            "mode": args.mode,
            "starting_head_epoch": checkpoint["epoch"],
            "training_epochs": 1,
            "model_id": model_id,
            "model_and_tokenizer_revision": revision,
            "last_block_state_dict": last_block.state_dict(),
            "model_state_dict": head.state_dict(),
            "feature_mean": checkpoint["feature_mean"],
            "feature_scale": checkpoint["feature_scale"],
            "validation_mae": validation_mae,
        },
        run_dir / f"{args.mode}.pt",
    )
    print(f"{args.mode} | validation MAE: {validation_mae:.6f}")


if __name__ == "__main__":
    main()
