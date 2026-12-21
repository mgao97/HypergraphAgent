"""HypergraphAgent 最小可运行示例（pip install 之后即可，无需启动服务）。

安装：pip install HypergraphAgent
运行：python example.py

做四件事：
1. 从文本构建一个超图，打印规模与度统计
2. 计算超图 PageRank
3. 载入内置带标签数据集（社区结构）
4. 训练 HGNN 节点分类并打印 train/val/test 指标
"""

from __future__ import annotations

import time

from hyper_engine.build import hypergraph_from_edge_text
from hyper_engine.compute import HyperCompute
from hyper_ml.datasets import build_builtin
from hyper_ml.trainer import train_node_classification


def main() -> None:
    # 1. 从文本构建超图（每行一条超边，节点用空格分隔）
    text = """
    Alice Bob Carol
    Bob Dave
    Carol Dave Erin
    """
    hg = hypergraph_from_edge_text(text, name="toy")
    info = HyperCompute.get_hypergraph_info(hg, {})
    print("[1] 文本构建的超图：")
    print("    节点", info["num_nodes"], "超边", info["num_hyperedges"],
          "关联", info["num_incidences"], "密度", round(info["density"], 4))
    print("    节点度统计:", info["node_degree_stats"])

    # 2. 超图原生 PageRank（节点-超边随机游走）
    pr = HyperCompute.compute_hypergraph_pagerank(hg, {"top_k": 3})
    print("[2] 超图 PageRank Top3:")
    for row in pr["top_nodes"]:
        print("    ", row["node_name"], row["score"])

    # 3. 内置带标签数据集（用于节点分类）
    data = build_builtin("hypergraph-small")
    print("[3] 内置数据集 hypergraph-small:",
          data.num_nodes, "节点,", data.num_hyperedges, "超边,",
          data.node_feat.shape[1], "维特征")

    # 4. 训练 HGNN 并评估
    t0 = time.time()
    result = train_node_classification(
        data, model="hgnn", hidden=16, epochs=60, seed=42
    )
    print("[4] 训练完成，用时 %.1fs，best_epoch=%s" % (time.time() - t0, result["best_epoch"]))
    for split in ("train", "val", "test"):
        m = result["metrics"][split]
        print("    %-5s accuracy=%.4f  macro_f1=%.4f  (n=%d)" % (
            split, m["accuracy"], m["macro_f1"], m["num_nodes"]))
    print("    特征来源:", result["data"]["feature_source"])
    print("    类别:", result["data"]["label_names"])


if __name__ == "__main__":
    main()
