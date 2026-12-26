"""Minimal runnable HypergraphAgent example (works after pip install; no server needed).

Install: pip install HypergraphAgent
Run: python example.py

It does four things:
1. Builds a hypergraph from text and prints its size and degree statistics
2. Computes hypergraph PageRank
3. Loads the built-in labeled dataset (community structure)
4. Trains an HGNN node classifier and prints train/val/test metrics
"""

from __future__ import annotations

import time

from hyper_engine.build import hypergraph_from_edge_text
from hyper_engine.compute import HyperCompute
from hyper_ml.datasets import build_builtin
from hyper_ml.trainer import train_node_classification


def main() -> None:
    # 1. Build a hypergraph from text (one hyperedge per line; nodes are space-separated)
    text = """
    Alice Bob Carol
    Bob Dave
    Carol Dave Erin
    """
    hg = hypergraph_from_edge_text(text, name="toy")
    info = HyperCompute.get_hypergraph_info(hg, {})
    print("[1] Hypergraph built from text:")
    print("    nodes", info["num_nodes"], "hyperedges", info["num_hyperedges"],
          "incidences", info["num_incidences"], "density", round(info["density"], 4))
    print("    node degree stats:", info["node_degree_stats"])

    # 2. Hypergraph-native PageRank (node-hyperedge random walk)
    pr = HyperCompute.compute_hypergraph_pagerank(hg, {"top_k": 3})
    print("[2] Hypergraph PageRank Top3:")
    for row in pr["top_nodes"]:
        print("    ", row["node_name"], row["score"])

    # 3. Built-in labeled dataset (for node classification)
    data = build_builtin("hypergraph-small")
    print("[3] Built-in dataset hypergraph-small:",
          data.num_nodes, "nodes,", data.num_hyperedges, "hyperedges,",
          data.node_feat.shape[1], "features")

    # 4. Train HGNN and evaluate
    t0 = time.time()
    result = train_node_classification(
        data, model="hgnn", hidden=16, epochs=60, seed=42
    )
    print("[4] Training finished in %.1fs, best_epoch=%s" % (time.time() - t0, result["best_epoch"]))
    for split in ("train", "val", "test"):
        m = result["metrics"][split]
        print("    %-5s accuracy=%.4f  macro_f1=%.4f  (n=%d)" % (
            split, m["accuracy"], m["macro_f1"], m["num_nodes"]))
    print("    feature source:", result["data"]["feature_source"])
    print("    classes:", result["data"]["label_names"])


if __name__ == "__main__":
    main()
