# Scientific ML Lifecycle Engineering — ESM-2/CYP2C19

## Applied Scientific ML — ESM‑2 for CYP2C19 Abundance Prediction

Build a reproducible scientific ML workflow that starts with an existing pretrained protein model and experimental data, then progresses through model adaptation, evaluation, benchmarking, governance and deployment.

**Scientific question:**

Can representations from ESM-2 predict experimentally measured CYP2C19 protein variant abundance, and how reliable are those predictions on held-out variants?

**Engineering question:**

Can we build a reliable, reproducible workflow for preparing data, running a pretrained model, training and evaluating a predictor, versioning artifacts, and deploying approved model versions?

Scientific workload	ESM-2 + CYP2C19 VAMP-seq

## Release 1 — Data Engineering & Model Execution

### What we have demonstrated

From the code and execution output:

- The experimental dataset loaded successfully: 8,149 rows.
- Ten supported variants were selected and applied to the 490-residue reference, with checks on mutation position and the original residue.
- ESM-2 generated token-level representations of shape `(10, 492, 320)`.
- Masked mean pooling produced one 320-dimensional embedding per variant: `(10, 320)`.
- The residue-count assertion passed, and all final embedding values were finite.
- Each embedding remained aligned with its variant identifier and experimental score in the current run.

## Release 2 -  Training, Evaluation and Reproducibility

### Results

The epoch-17 model had an MAE of 0.235030 across 1,212 held-out variants. That means its guesses missed the lab measurements by about 0.235 score units on average. Its Spearman score was 0.425516. The model’s ranking had some agreement with the lab ranking, with plenty of variants still out of order.

Training repeats. A seed is the number that controls the shuffle, like putting the same deck of cards in a different order.

| Shuffle seed | Best epoch | Validation MAE | Spearman |
|---|---:|---:|---:|
| 42 | 17 | 0.207250 | 0.470168 |
| 43 | 12 | 0.207786 | 0.462763 |
| 44 | 9 | 0.207622 | 0.460681 |

### Error Analysis

The average error changed by only 0.000536 from best to worst. The best stopping point moved from epoch 9 to 17. Across these three runs, the shuffle affected when the model did best more than how well it did.

Where it missed. For the lowest-scoring quarter of test variants, the model guessed 0.296162 too high on average. Four of its five biggest individual misses went in the other direction. The largest was variant #2789, where the lab measured 0.671 and the model guessed −0.677.

### Model choice and reproduction

We kept the original epoch-17 model. Its validation MAE was 0.207250,
compared with 0.242707 for the training-median baseline, 0.213173 after
one more epoch of head training, and 0.439114 after fine-tuning the
last ESM-2 block.

To reproduce the held-out results, run this from `esm2-cyp2c19/` on the
GPU machine with the project environment active:

```bash
python -m scripts.report_abundance_evaluation
```

The evaluator writes the individual predictions to
`outputs/cyp2c19_abundance/release2_test_predictions.csv`.

## Current Milestone: Release 3 — Performance Benchmarking

## What we have not yet demonstrated
- Scientific predictive value: ESM-2 generated embeddings, but we haven't established whether they contain enough information to predict experimental CYP2C19 abundance.
- Model training: No prediction head, loss function, optimizer or training loop has been implemented.
- Artifact persistence: Embeddings were generated and inspected, but not yet saved as reusable, versioned artifacts.

### References 

- Scientific sources: Boyle et al. (2024), Rubin et al. (2025), Lin et al. (2023), UniProt and HGVS.
- Implementation references: MaveDB API, Hugging Face ESM and PyTorch documentation.
