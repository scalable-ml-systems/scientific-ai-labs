import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

abundance_dir = Path("outputs/cyp2c19_abundance")
embedding_dir = Path("outputs/esm2_cyp2c19_full")

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["test", "validation"], default="test")
parser.add_argument("--checkpoint", type=Path, default=(
    abundance_dir / "mlflow_frozen_head_20ep/best_abundance_predictor.pt"
))
args = parser.parse_args()

split = pd.read_csv(abundance_dir / "position_split.csv")
metadata = pd.read_csv(embedding_dir / "cyp2c19_embedding_metadata.csv")
embeddings = np.load(embedding_dir / "cyp2c19_esm2_embeddings.npy", allow_pickle=False)
keys = ["embedding_row", "variant_id"]
if not split[keys].equals(metadata[keys]) or embeddings.shape != (len(metadata), 320):
    raise ValueError("Variant IDs and saved embedding rows do not line up")

selected = split["split"].eq(args.split).to_numpy()
device = torch.device("cuda")
checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
features = torch.from_numpy(embeddings[selected]).to(device, dtype=torch.float32)

head = torch.nn.Linear(320, 1).to(device)
head.load_state_dict(checkpoint["model_state_dict"])
head.eval()

with torch.inference_mode():
    scaled = (features - checkpoint["feature_mean"]) / checkpoint["feature_scale"]
    predicted = head(scaled).squeeze(-1).cpu().numpy()

results = split.loc[selected, ["variant_id"]].copy()
results["measured"] = metadata.loc[selected, "experimental_abundance_score"].to_numpy()
results["predicted"] = predicted
results["error"] = results["predicted"] - results["measured"]
results["absolute_error"] = results["error"].abs()

ranks = results[["measured", "predicted"]].rank()
spearman = ranks["measured"].corr(ranks["predicted"])

print(f"{args.split} | epoch {checkpoint['epoch']} | {len(results)} variants")
print(f"MAE: {results['absolute_error'].mean():.6f}")
print(f"Spearman: {spearman:.6f}")

if args.split == "test":
    results.to_csv(abundance_dir / "release2_test_predictions.csv", index=False)
    print("\nFive biggest misses:")
    print(results.nlargest(5, "absolute_error").to_string(index=False))
    lowest = results.nsmallest(len(results) // 4, "measured")
    print(f"\nLowest measured quarter | average error: {lowest['error'].mean():+.6f}")
