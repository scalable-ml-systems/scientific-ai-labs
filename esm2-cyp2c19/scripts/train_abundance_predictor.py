import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_DIR = PROJECT_ROOT / "outputs/esm2_cyp2c19_full"
SPLIT_CSV = PROJECT_ROOT / "outputs/cyp2c19_abundance/position_split.csv"


def save_checkpoint(checkpoint: dict, checkpoint_path: Path) -> None:
    temporary_path = checkpoint_path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20, help="Final epoch number")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=SPLIT_CSV.parent)
    parser.add_argument("--track-mlflow", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.track_mlflow:
        train(args, parser)
        return

    try:
        import mlflow
    except ModuleNotFoundError as exc:
        if exc.name != "mlflow":
            raise
        parser.error("Install MLflow in this environment with python3 -m pip install mlflow.")

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("CYP2C19 Abundance Prediction")
    with mlflow.start_run(run_name=args.run_dir.resolve().name) as run:
        print(f"MLflow run ID: {run.info.run_id}")
        train(args, parser, tracker=mlflow)


def train(args: argparse.Namespace, parser: argparse.ArgumentParser, tracker=None) -> None:
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    best_checkpoint_path = args.run_dir / "best_abundance_predictor.pt"
    latest_checkpoint_path = args.run_dir / "latest_training_checkpoint.pt"
    if args.resume and not latest_checkpoint_path.is_file():
        parser.error(f"No training checkpoint found at {latest_checkpoint_path}")
    if not args.resume and (
        best_checkpoint_path.exists() or latest_checkpoint_path.exists()
    ):
        parser.error("A checkpoint already exists. Use a new --run-dir or --resume.")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)

    split_assignments = pd.read_csv(SPLIT_CSV)
    embedding_metadata = pd.read_csv(
        EMBEDDING_DIR / "cyp2c19_embedding_metadata.csv"
    )
    embeddings = np.load(
        EMBEDDING_DIR / "cyp2c19_esm2_embeddings.npy", allow_pickle=False
    )

    identity_columns = ["embedding_row", "variant_id"]
    if not split_assignments[identity_columns].equals(
        embedding_metadata[identity_columns]
    ):
        raise ValueError("Split and embedding metadata are not aligned")
    if embeddings.shape != (len(embedding_metadata), 320):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    def load_partition(split_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        rows = split_assignments["split"].eq(split_name).to_numpy()
        features = torch.from_numpy(embeddings[rows]).float()
        scores = torch.from_numpy(
            embedding_metadata.loc[rows, "experimental_abundance_score"]
            .to_numpy(dtype=np.float32)
        )
        return features, scores

    train_features, train_scores = load_partition("train")
    validation_features, validation_scores = load_partition("validation")

    # Scale both partitions using statistics from training only.
    feature_mean = train_features.mean(dim=0)
    feature_scale = train_features.std(dim=0, unbiased=False).clamp_min(1e-6)
    train_features = (train_features - feature_mean) / feature_scale
    validation_features = (validation_features - feature_mean) / feature_scale

    train_loader = DataLoader(
        TensorDataset(train_features, train_scores),
        batch_size=128,
        shuffle=True,
        num_workers=0,
    )

    training_median = float(np.median(train_scores.numpy()))
    model = nn.Linear(320, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.fill_(training_median)

    loss_function = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def evaluate_validation_mae() -> float:
        model.eval()
        with torch.no_grad():
            predictions = model(validation_features).squeeze(-1)
            return loss_function(predictions, validation_scores).item()

    start_epoch = 1
    best_validation_mae = float("inf")
    best_epoch = 0

    if args.resume:
        checkpoint = torch.load(
            latest_checkpoint_path, map_location="cpu", weights_only=True
        )
        start_epoch = checkpoint["epoch"] + 1
        if start_epoch > args.epochs:
            parser.error(f"Set --epochs to at least {start_epoch} to continue")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        # Restore after initialization and before iterating over the DataLoader.
        torch.set_rng_state(checkpoint["cpu_rng_state"])
        best_validation_mae = checkpoint["best_validation_mae"]
        best_epoch = checkpoint["best_epoch"]
        baseline_mae = checkpoint["baseline_mae"]
        print(f"Resuming from epoch {start_epoch}")
    else:
        baseline_mae = evaluate_validation_mae()
        print(f"Epoch 0 | median baseline validation MAE: {baseline_mae:.6f}")

    if tracker is not None:
        tracker.log_params({
            "model": f"Linear({model.in_features}, {model.out_features})",
            "optimizer": type(optimizer).__name__,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "loss": type(loss_function).__name__,
            "batch_size": train_loader.batch_size,
            "seed": args.seed,
            "start_epoch": start_epoch,
            "target_epoch": args.epochs,
            "resumed": args.resume,
            "train_variants": len(train_scores),
            "validation_variants": len(validation_scores),
        })
        tracker.log_metric("baseline_validation_mae", baseline_mae, step=0)
        tracker.log_artifact(str(SPLIT_CSV), artifact_path="inputs")
        tracker.log_artifact(
            str(EMBEDDING_DIR / "cyp2c19_embedding_manifest.json"),
            artifact_path="inputs",
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        training_absolute_error = 0.0

        for batch_features, batch_scores in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_features).squeeze(-1)
            loss = loss_function(predictions, batch_scores)
            loss.backward()
            optimizer.step()
            if tracker is not None:
                training_absolute_error += loss.item() * batch_scores.numel()

        validation_mae = evaluate_validation_mae()
        print(f"Epoch {epoch:2d} | validation MAE: {validation_mae:.6f}")

        if validation_mae < best_validation_mae:
            best_validation_mae = validation_mae
            best_epoch = epoch
            save_checkpoint(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_mean": feature_mean,
                    "feature_scale": feature_scale,
                    "epoch": best_epoch,
                    "validation_mae": best_validation_mae,
                },
                best_checkpoint_path,
            )

        save_checkpoint(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "cpu_rng_state": torch.get_rng_state(),
                "best_validation_mae": best_validation_mae,
                "best_epoch": best_epoch,
                "baseline_mae": baseline_mae,
            },
            latest_checkpoint_path,
        )

        if tracker is not None:
            tracker.log_metrics({
                "train_mae_during_updates": training_absolute_error / len(train_scores),
                "validation_mae": validation_mae,
            }, step=epoch)

    if tracker is not None:
        tracker.log_metric("best_validation_mae", best_validation_mae, step=best_epoch)
        tracker.log_param("best_epoch", best_epoch)
        tracker.log_artifact(str(best_checkpoint_path), artifact_path="checkpoints")

    print(f"Best validation MAE: {best_validation_mae:.6f} (epoch {best_epoch})")
    print(f"Baseline − best MAE: {baseline_mae - best_validation_mae:+.6f}")


if __name__ == "__main__":
    main()
