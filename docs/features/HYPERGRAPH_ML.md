# Hypergraph neural networks

`hyper_ml` implements four hypergraph convolutional models in numpy and scipy. No deep-learning framework is required.

## Models

| Name | Propagation |
| --- | --- |
| `hgnn` | symmetric normalized spectral convolution: `Dv^-1/2 H W De^-1 H^T Dv^-1/2` |
| `hgcn` | random-walk style normalization: `Dv^-1 H W De^-1 H^T` |
| `hnhn` | two-stage node-hyperedge propagation with a nonlinearity between the stages |
| `unignn` | GCN-style propagation after clique expansion (`A = H W H^T`, self-loops added) |

The names are registered in `MODELS` in `hyper_ml/operators.py`.

## Training and inference

`train_hypergraph_model` trains a node-classification model as an async job: the call returns `async=true` and a `job_id`, and the client polls it to a terminal state. The current hypergraph must have `node_label`; `node_feat` and the train/val/test masks are optional.

Defaults: `hidden=16`, `layers=2`, `dropout=0.5`, `lr=0.05`, `epochs=200`, `weight_decay=0.0005`, `patience=60`, `seed=42`, `save=true`.

`infer_hypergraph_model` loads a saved artifact by `model_id` and returns predictions; when the hypergraph has labels it also reports accuracy and macro-F1.

## Implementation

- `hyper_ml/model.py`: forward pass, loss and gradient, Adam optimizer.
- `hyper_ml/trainer.py` / `hyper_ml/infer.py`: training and inference entry points.
- `hyper_ml/metrics.py`: accuracy, macro-F1, confusion matrix and a classification report.
- `hyper_ml/artifact_store.py`: saved model artifacts.
