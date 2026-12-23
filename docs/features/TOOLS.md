# Tool catalog

25 tools in 9 groups, defined in `hyper_engine/tool_catalog.py`. HTTP (`/tools`, `/sessions/{sid}/tools/{name}`), MCP and the agent read the same specs.

## Tools

| Group | Tool | Layer | Purpose |
| --- | --- | --- | --- |
| data | `load_hypergraph` | session | Load a hypergraph from hyperedge text and replace the current graph |
| data | `clear_hypergraph` | session | Clear the current graph |
| data | `get_hypergraph_info` | compute | Size and structure summary: nodes, hyperedges, incidences, density, degree distribution |
| structure | `compute_node_degrees` | compute | Node degree distribution and the highest-degree nodes |
| structure | `compute_hyperedge_cardinalities` | compute | Hyperedge cardinality distribution and the largest hyperedges |
| structure | `find_s_connected_components` | compute | Nodes sharing at least s hyperedges, grouped into components |
| structure | `get_hyperedge_members` | compute | Nodes contained in a hyperedge |
| structure | `get_node_hyperedges` | compute | Hyperedges containing a node |
| structure | `find_isolated_nodes` | compute | Nodes that belong to no hyperedge |
| transform | `to_clique_graph` | compute | Clique expansion; the edge weight is the sum of shared hyperedge weights |
| transform | `to_star_graph` | compute | Star expansion into a node-hyperedge bipartite graph |
| centrality | `compute_centrality` | compute | Degree, betweenness, closeness, eigenvector or PageRank centrality on the clique-expanded graph |
| centrality | `compute_hypergraph_pagerank` | compute | Native hypergraph PageRank over node-hyperedge random walks |
| community | `detect_communities` | compute | Louvain, greedy modularity or label propagation on the clique-expanded graph |
| path | `shortest_path` | compute | Shortest path between two nodes on the clique-expanded graph |
| path | `average_shortest_path_length` | compute | Average shortest path in the largest connected component |
| similarity | `hyperedge_similarity` | compute | Jaccard similarity of the member-node sets |
| similarity | `node_similarity` | compute | Jaccard similarity of the incident-hyperedge sets |
| dataset | `list_datasets` | session | List global and user datasets |
| dataset | `load_dataset` | session | Load a dataset into the session and replace the current graph |
| dataset | `list_builtin_datasets` | service | List built-in datasets with labels and masks |
| ml | `train_hypergraph_model` | service | Train a node-classification HGNN (async job) |
| ml | `infer_hypergraph_model` | service | Infer with a saved model |
| ml | `list_models` | service | List saved model artifacts |
| ml | `delete_model` | service | Delete a saved model artifact |

## Execution layers

- **compute** (16 tools): implemented in `hyper_engine/compute.py`, registered in `compute.TOOL_METHODS`; they read the current hypergraph only.
- **session** (4 tools): handled by `hyper_engine/service.py`; they change the session's hypergraph.
- **service** (5 tools): handled by `hyper_engine/service.py`; they need a user id or submit an async job.

Parameters, defaults and return shapes are in each catalog entry's `inputSchema` and `description`; `GET /tools` returns them.
