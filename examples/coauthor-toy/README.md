# 小型合著超图示例（coauthor-toy）

这是一个**仿 iGraph `examples/multi-table-csv` 格式**的示例：一个场景一个文件夹，里面是数据文件 + README，说明有什么数据、怎么载入、应该看到什么结果。

与 iGraph 不同，HypergraphAgent 没有网页构图界面，所以把 iGraph 的"上传 CSV → 选主外键 → 建图"换成"用 `load_hypergraph` 工具载入超边列表 → 调引擎工具分析"。

## 数据：`hyperedges.txt`

- 每行一篇论文，该行是用空格分隔的作者列表（一条超边）。
- 共 **20 位作者、28 篇论文、75 个"作者-论文"关联**。
- 作者分成 4 个研究方向（每组 5 人），同时包含跨组合作：

| 小组 | 成员 |
|---|---|
| A 组（图机器学习） | Alice, Bob, Carol, Dave, Erin |
| B 组（自然语言处理） | Frank, Grace, Heidi, Ivan, Judy |
| C 组（计算机视觉） | Kevin, Lily, Mina, Noah, Olivia |
| D 组（系统） | Peter, Quinn, Rita, Sam, Tina |

数据示例（前 5 行）：

```text
Alice Bob Carol
Bob Dave
Carol Dave Erin
Alice Erin
Bob Carol Dave
```

完整文件见同目录 `hyperedges.txt`。

## 怎么使用

### 方式一：命令行 REPL（最像 iGraph 的"一步步点界面"，这里换成一步步敲工具）

先在一个终端启动引擎（仓库根目录）：

```bash
python -m hyper_engine api
```

另开一个终端进入交互式 REPL：

```bash
python scripts/engine_repl.py
```

依次输入（也可直接运行下面的便捷脚本）：

```text
load_hypergraph {"hyperedge_text":"Alice Bob Carol\nBob Dave\nCarol Dave Erin\n...（完整文本见 hyperedges.txt）","name":"coauthor-toy"}
get_hypergraph_info
compute_node_degrees {"top_k":5}
compute_hypergraph_pagerank {"top_k":5}
detect_communities {"algorithm":"louvain"}
```

### 方式二：运行本目录附带的便捷脚本（自动读取 hyperedges.txt 并调用上述工具）

需要引擎在线：

```bash
python examples/coauthor-toy/run.py
```

### 方式三：Swagger 页面

引擎启动后访问 `http://127.0.0.1:21121/docs`，先创建会话，再调用工具接口（`POST /sessions/{session_id}/tools/{tool_name}`，请求体 `{"arguments": {...}}`）。

## 预期结果（实测）

```text
节点数：20
超边数：28
关联数：75
密度：0.133929
节点度：mean=3.75, median=4.0, min=2, max=5, std=0.6982

节点度 Top5：Carol=5, Heidi=5, Dave=4, Bob=4, Grace=4
超图 PageRank Top5：
  Heidi  0.062994
  Carol  0.062646
  Frank  0.052966
  Quinn  0.052861
  Ivan   0.052859
Louvain：4 个社群，modularity=0.507461
  社群1（5 人）：Alice, Bob, Carol, Dave, Erin
  社群2（5 人）：Frank, Grace, Heidi, Ivan, Judy
  社群3（5 人）：Kevin, Lily, Mina, Noah, Olivia
  社群4（5 人）：Quinn, Rita, Sam, Tina, Peter
```

> 说明：数据为合成的演示数据（人名与论文关系均为虚构），用于展示超图载入、结构统计、中心性与社群发现；它不是从真实论文抓取的引文网络。
