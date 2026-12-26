"""HyperGraphData IO layer: supports .npz and .json persistence.

JSON uses the ``hypergraph_data.v1`` schema (aligned with iGraph's graph_data.v1),
with fields matching HyperGraphData constructor parameters one-to-one; NPZ stores large arrays in numpy's native format,
suitable for large data such as feature matrices and masks.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np

if TYPE_CHECKING:
    from hyper_engine.hypergraph_data import HyperGraphData

SCHEMA = "hypergraph_data.v1"


# ----------------------------------------------------------------------
# Unified entry points
# ----------------------------------------------------------------------


def save_hypergraph_data(hypergraph: "HyperGraphData", path: str) -> None:
    """Save HyperGraphData by suffix (.json -> JSON, anything else -> npz)."""
    if os.path.splitext(path)[1].lower() == ".json":
        save_hypergraph_json(hypergraph, path)
        return
    save_hypergraph_npz(hypergraph, path)


def load_hypergraph_data(path: str, cls: type["HyperGraphData"]) -> "HyperGraphData":
    """Load HyperGraphData by suffix."""
    if os.path.splitext(path)[1].lower() == ".json":
        return load_hypergraph_json(path, cls)
    return load_hypergraph_npz(path, cls)


# ----------------------------------------------------------------------
# NPZ
# ----------------------------------------------------------------------


def save_hypergraph_npz(hypergraph: "HyperGraphData", path: str) -> None:
    data: Dict[str, Any] = {
        "_schema": np.array(SCHEMA),
        "_num_nodes": np.array(hypergraph.num_nodes, dtype=np.int64),
        "_num_hyperedges": np.array(hypergraph.num_hyperedges, dtype=np.int64),
        "_name": np.array(hypergraph.name),
        "hyperedge_index": hypergraph.hyperedge_index,
    }
    if hypergraph.hypergraph_desc is not None:
        data["_hypergraph_desc"] = np.array(hypergraph.hypergraph_desc, dtype=object)
    if hypergraph.metadata:
        data["_metadata_json"] = np.array(
            json.dumps(hypergraph.metadata, ensure_ascii=False), dtype=object
        )
    if hypergraph.transform_log:
        data["_transform_log"] = np.array(hypergraph.transform_log, dtype=object)

    _put_optional(data, "hyperedge_weight", hypergraph.hyperedge_weight)
    _put_optional(data, "node_feat", hypergraph.node_feat)
    _put_optional(data, "hyperedge_feat", hypergraph.hyperedge_feat)

    if hypergraph.node_label is not None:
        nl = hypergraph.node_label
        data["node_label"] = nl.astype(str) if nl.dtype == object else nl
        data["_node_label_dtype"] = np.array(str(nl.dtype))
    if hypergraph.hyperedge_label is not None:
        hl = hypergraph.hyperedge_label
        data["hyperedge_label"] = hl.astype(str) if hl.dtype == object else hl
        data["_hyperedge_label_dtype"] = np.array(str(hl.dtype))
    if hypergraph.node_type is not None:
        data["node_type"] = hypergraph.node_type.astype(str)
    if hypergraph.hyperedge_type is not None:
        data["hyperedge_type"] = hypergraph.hyperedge_type.astype(str)

    if hypergraph.node_text is not None:
        data["node_text"] = np.array(hypergraph.node_text, dtype=object)
    if hypergraph.hyperedge_text is not None:
        data["hyperedge_text"] = np.array(hypergraph.hyperedge_text, dtype=object)
    if hypergraph.label_names is not None:
        data["label_names"] = np.array(hypergraph.label_names, dtype=str)

    for key, mask in (
        ("train_mask", hypergraph.train_mask),
        ("val_mask", hypergraph.val_mask),
        ("test_mask", hypergraph.test_mask),
    ):
        if mask is not None:
            data[key] = mask

    if hypergraph.id2node:
        data["node_map_ids"] = np.array(list(hypergraph.id2node.keys()), dtype=np.int64)
        data["node_map_names"] = np.array(list(hypergraph.id2node.values()), dtype=str)
    if hypergraph.id2hedge:
        data["hedge_map_ids"] = np.array(list(hypergraph.id2hedge.keys()), dtype=np.int64)
        data["hedge_map_names"] = np.array(list(hypergraph.id2hedge.values()), dtype=str)

    np.savez(path, **data)


def load_hypergraph_npz(path: str, cls: type["HyperGraphData"]) -> "HyperGraphData":
    raw = np.load(path, allow_pickle=True)

    schema = str(raw["_schema"]) if "_schema" in raw else SCHEMA
    if schema != SCHEMA:
        raise ValueError(f"不支持的 NPZ schema: {schema}")

    metadata = _parse_json_field(raw, "_metadata_json")
    transform_log = raw["_transform_log"].tolist() if "_transform_log" in raw else None

    id2node = _parse_id_map(raw, "node_map_ids", "node_map_names")
    id2hedge = _parse_id_map(raw, "hedge_map_ids", "hedge_map_names")

    node_label = _restore_label(raw, "node_label", "_node_label_dtype")
    hyperedge_label = _restore_label(raw, "hyperedge_label", "_hyperedge_label_dtype")

    return cls(
        num_nodes=int(raw["_num_nodes"]),
        num_hyperedges=int(raw["_num_hyperedges"]) if "_num_hyperedges" in raw else None,
        hyperedge_index=raw["hyperedge_index"],
        id2node=id2node,
        id2hedge=id2hedge,
        hyperedge_weight=_opt(raw, "hyperedge_weight"),
        node_feat=_opt(raw, "node_feat"),
        hyperedge_feat=_opt(raw, "hyperedge_feat"),
        node_label=node_label,
        node_type=_opt_list(raw, "node_type"),
        hyperedge_label=hyperedge_label,
        hyperedge_type=_opt_list(raw, "hyperedge_type"),
        label_names=_opt_list(raw, "label_names"),
        node_text=_opt_list(raw, "node_text"),
        hyperedge_text=_opt_list(raw, "hyperedge_text"),
        hypergraph_desc=str(raw["_hypergraph_desc"]) if "_hypergraph_desc" in raw else None,
        train_mask=_opt(raw, "train_mask"),
        val_mask=_opt(raw, "val_mask"),
        test_mask=_opt(raw, "test_mask"),
        name=str(raw["_name"]) if "_name" in raw else "",
        metadata=metadata,
        transform_log=transform_log,
    )


# ----------------------------------------------------------------------
# JSON (hypergraph_data.v1)
# ----------------------------------------------------------------------


def save_hypergraph_json(hypergraph: "HyperGraphData", path: str) -> None:
    doc: Dict[str, Any] = {
        "schema": SCHEMA,
        "num_nodes": int(hypergraph.num_nodes),
        "num_hyperedges": int(hypergraph.num_hyperedges),
        "name": hypergraph.name,
        "hyperedge_index": hypergraph.hyperedge_index.tolist(),
    }
    if hypergraph.hypergraph_desc is not None:
        doc["hypergraph_desc"] = hypergraph.hypergraph_desc
    if hypergraph.metadata:
        doc["metadata"] = hypergraph.metadata
    if hypergraph.transform_log:
        doc["transform_log"] = list(hypergraph.transform_log)
    if hypergraph.id2node:
        doc["id2node"] = {str(k): str(v) for k, v in hypergraph.id2node.items()}
    if hypergraph.id2hedge:
        doc["id2hedge"] = {str(k): str(v) for k, v in hypergraph.id2hedge.items()}

    _put_json(doc, "hyperedge_weight", hypergraph.hyperedge_weight)
    _put_json(doc, "node_feat", hypergraph.node_feat)
    _put_json(doc, "hyperedge_feat", hypergraph.hyperedge_feat)
    _put_json(doc, "node_label", hypergraph.node_label)
    _put_json(doc, "node_type", hypergraph.node_type)
    _put_json(doc, "hyperedge_label", hypergraph.hyperedge_label)
    _put_json(doc, "hyperedge_type", hypergraph.hyperedge_type)
    _put_json(doc, "train_mask", hypergraph.train_mask)
    _put_json(doc, "val_mask", hypergraph.val_mask)
    _put_json(doc, "test_mask", hypergraph.test_mask)
    if hypergraph.node_text is not None:
        doc["node_text"] = list(hypergraph.node_text)
    if hypergraph.hyperedge_text is not None:
        doc["hyperedge_text"] = list(hypergraph.hyperedge_text)
    if hypergraph.label_names is not None:
        doc["label_names"] = list(hypergraph.label_names)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)


def load_hypergraph_json(path: str, cls: type["HyperGraphData"]) -> "HyperGraphData":
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict):
        raise ValueError("JSON 根对象必须为 object")

    schema = str(doc.get("schema", SCHEMA))
    if schema != SCHEMA:
        raise ValueError(f"不支持的 JSON schema: {schema}")
    if "hyperedge_index" not in doc:
        raise ValueError("JSON 缺少必填字段: hyperedge_index")

    hyperedge_index = np.asarray(doc["hyperedge_index"], dtype=np.int64)
    if not (hyperedge_index.ndim == 2 and hyperedge_index.shape[0] == 2):
        raise ValueError("hyperedge_index 必须是 shape [2, nnz] 的二维数组")

    num_nodes = int(doc.get("num_nodes", 0))
    num_hyperedges = doc.get("num_hyperedges")
    num_hyperedges = int(num_hyperedges) if num_hyperedges is not None else None

    metadata = doc.get("metadata")
    if not isinstance(metadata, dict):
        metadata = None
    transform_log = doc.get("transform_log")
    if not isinstance(transform_log, list):
        transform_log = None

    id2node = _json_id_map(doc.get("id2node"))
    id2hedge = _json_id_map(doc.get("id2hedge"))

    return cls(
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        hyperedge_index=hyperedge_index,
        id2node=id2node,
        id2hedge=id2hedge,
        hyperedge_weight=_json_array(doc.get("hyperedge_weight"), np.float32),
        node_feat=_json_array(doc.get("node_feat"), np.float32),
        hyperedge_feat=_json_array(doc.get("hyperedge_feat"), np.float32),
        node_label=_json_label(doc.get("node_label")),
        node_type=_json_str_list(doc.get("node_type")),
        hyperedge_label=_json_label(doc.get("hyperedge_label")),
        hyperedge_type=_json_str_list(doc.get("hyperedge_type")),
        label_names=_json_str_list(doc.get("label_names")),
        node_text=_json_str_list(doc.get("node_text")),
        hyperedge_text=_json_str_list(doc.get("hyperedge_text")),
        hypergraph_desc=doc.get("hypergraph_desc"),
        train_mask=_json_mask(doc.get("train_mask")),
        val_mask=_json_mask(doc.get("val_mask")),
        test_mask=_json_mask(doc.get("test_mask")),
        name=str(doc.get("name", "")),
        metadata=metadata,
        transform_log=transform_log,
    )


# ----------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------


def _opt(raw, key: str) -> Optional[np.ndarray]:
    return raw[key] if key in raw else None


def _opt_list(raw, key: str) -> Optional[List[str]]:
    return raw[key].tolist() if key in raw else None


def _put_optional(data: Dict[str, Any], key: str, value: Optional[np.ndarray]) -> None:
    if value is not None:
        data[key] = value


def _put_json(doc: Dict[str, Any], key: str, value: Optional[np.ndarray]) -> None:
    if value is not None:
        doc[key] = value.tolist()


def _parse_json_field(raw, key: str) -> Optional[Dict[str, Any]]:
    if key not in raw:
        return None
    try:
        payload = json.loads(str(raw[key]))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _parse_id_map(raw, ids_key: str, names_key: str) -> Optional[Dict[int, str]]:
    if ids_key not in raw or names_key not in raw:
        return None
    ids = raw[ids_key].tolist()
    names = raw[names_key].tolist()
    return {int(i): str(n) for i, n in zip(ids, names)}


def _restore_label(raw, key: str, dtype_key: str) -> Optional[np.ndarray]:
    if key not in raw:
        return None
    arr = raw[key]
    if dtype_key in raw and str(raw[dtype_key]) == "object":
        return arr.astype(object)
    return arr


def _json_id_map(value: Any) -> Optional[Dict[int, str]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("id2node/id2hedge 必须是 object")
    return {int(k): str(v) for k, v in value.items()}


def _json_array(value: Any, dtype) -> Optional[np.ndarray]:
    if value is None:
        return None
    return np.asarray(value, dtype=dtype)


def _json_label(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    if arr.dtype.kind in ("U", "S", "O"):
        return arr.astype(object)
    if arr.dtype.kind in ("i", "u"):
        return arr.astype(np.int64)
    return arr.astype(np.float32)


def _json_str_list(value: Any) -> Optional[List[str]]:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("字符串列表字段必须是 list")
    return [str(x) for x in value]


def _json_mask(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    return np.asarray(value, dtype=bool)
