# Incidence matrix COO as the hypergraph data model

A hyperedge can connect any number of nodes, so the engine stores a hypergraph as an incidence matrix `H` of
shape `[num_nodes, num_hyperedges]` in COO form: `hyperedge_index[0]` holds node ids, `hyperedge_index[1]`
holds hyperedge ids, and `hyperedge_ptr` is an optional CSR-style offset per hyperedge.

This representation keeps every operation on one structure. Node degree and hyperedge cardinality are row and
column sums, s-connectivity and similarity are set operations over the rows, and the HGNN operators in
`hyper_ml/operators.py` take `H` and two degree matrices directly. The container is read-only; an edit builds
a new object, so algorithms and models always read a consistent snapshot. Persistence follows the same shape:
`hypergraph_data.v1` JSON or NPZ.

The cost is expressiveness. A hypergraph has no edge direction and no typed edges; single memberships carry
only the values in optional arrays such as `hyperedge_weight`, `hyperedge_type` and `hyperedge_text`. Cases
that need richer relations have to be modelled through those side arrays.
