# Hypergraph data model

`HyperGraphData` is the only in-memory representation: an incidence matrix in COO form plus optional arrays. The engine, the algorithms and the HGNN models all read this object.

## Incidence matrix

A hyperedge can contain any number of nodes, so the model stores memberships as an incidence matrix `H` of shape `[num_nodes, num_hyperedges]` in COO form:

```
hyperedge_index[0] = node id
hyperedge_index[1] = hyperedge id
shape              = [2, nnz]
```

`hyperedge_ptr` is an optional CSR-style offset per hyperedge; without it the offsets are derived from `hyperedge_index`.

Other fields:

| Field | Shape / type | Meaning |
| --- | --- | --- |
| `num_nodes` / `num_hyperedges` | int | size |
| `hyperedge_weight` | `[M]` float | hyperedge weights |
| `node_feat` / `hyperedge_feat` | `[N, *]` / `[M, *]` float | features |
| `node_text` / `hyperedge_text` | list of str | names or text |
| `hypergraph_desc` | str | description |
| `node_label` / `hyperedge_label` | `[N]` or `[N, C]` | labels |
| `node_type` / `hyperedge_type` | list of str | type names |
| `train_mask` / `val_mask` / `test_mask` | `[N]` bool | node split masks |
| `label_names` | list of str | class names |
| `id2node` / `id2hedge` | `{int: str}` | name maps |

The object is read-only. Any edit constructs a new `HyperGraphData`, so algorithms and models always see one consistent snapshot.

## Serialization

The format is chosen by file extension: `.json` uses `hypergraph_data.v1`, any other extension is NPZ.

`hypergraph_data.v1` requires `hyperedge_index`; the name `schema` must equal `hypergraph_data.v1` (it may be omitted). Saving writes `schema`, `num_nodes`, `num_hyperedges`, `name`, `hyperedge_index` and every optional field that is present. NPZ stores the arrays under the same field names, with metadata fields prefixed by an underscore (`_schema`, `_num_nodes`, `_num_hyperedges`, `_name`, `_node_label_dtype`, `_metadata_json`, ...).

## Built-in datasets

Three generated datasets are defined in `hyper_ml/datasets.py`. They are synthetic hypergraphs built from community structure, not the original Cora/Citeseer datasets; the names keep their class counts and feature sizes.

| `dataset_id` | Classes × nodes | Nodes | Features | Hyperedges per class | Seed |
| --- | --- | --- | --- | --- | --- |
| `hypergraph-cora-mini` | 5 × 40 | 200 | 32 | 12 | 1 |
| `hypergraph-citeseer-mini` | 6 × 40 | 240 | 48 | 10 | 7 |
| `hypergraph-small` | 3 × 20 | 60 | 16 | 8 | 42 |

Each dataset has node labels and train/val/test masks (20% / 20% / 60%).
