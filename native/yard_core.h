/*
 * yard_core.h — local machine-code routing core for the marshalling-yard
 * path engine (ai-infra-066).
 *
 * The core is a pure C11 ABI shared library.  It is intentionally independent
 * of Python so the same machine code can be exercised through ctypes, a CPython
 * extension, or the command line.
 *
 * Numerics contract
 * -----------------
 *  - Edge weights are positive integers supplied as int64_t with an explicit
 *    byte stride (numpy-style strided/reverse views are supported, including
 *    negative strides).
 *  - Dijkstra labels are int64_t.  Every relaxation is accumulated in
 *    __int128 and checked against INT64_MAX, so a narrow-width wrap (the
 *    historical int32 "negative cost" defect) is impossible by construction.
 *  - Equal-cost paths are broken deterministically by the node alphabetical
 *    ordinal rank sequence (then edge-id sequence), exactly matching the
 *    pure-Python interpreter standard.
 */
#ifndef YARD_CORE_H
#define YARD_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Leg / batch status codes. */
#define YARD_OK 0
#define YARD_NO_ROUTE 1
#define YARD_BAD_ARG 2
#define YARD_OVERFLOW 3
#define YARD_NO_BACKUP 4 /* primary OK, forbidden-edge detour absent */

typedef struct YardGraph YardGraph;

/* One primary/backup leg result, ABI-stable (24 bytes, naturally aligned). */
typedef struct {
    int64_t cost;       /* total path cost in integer weight units */
    int32_t status;     /* YARD_* code */
    int32_t first_edge; /* canonical edge id of the first path edge, -1 if none */
    int32_t nnodes;     /* number of nodes on the reconstructed path */
    int32_t reserved;
} YardLeg;

/*
 * Build the CSR graph from strided edge arrays.
 *   src/dst : int32_t node ids, byte stride may be negative.
 *   w       : int64_t positive weights, byte stride may be negative.
 *   rank    : int32_t alphabetical ordinal per node (may be NULL -> id order).
 * All pointers remain owned by the caller; the core copies everything it
 * needs into compact CSR storage.
 */
YardGraph *yard_graph_new(int32_t n_nodes, int32_t m_edges,
                         const void *src_base, int64_t src_stride_bytes,
                         const void *dst_base, int64_t dst_stride_bytes,
                         const void *w_base,   int64_t w_stride_bytes,
                         const void *rank_base, int64_t rank_stride_bytes);

void yard_graph_free(YardGraph *g);

/* Replace the whole per-edge blocked flag array (uint8, any byte stride). */
int yard_set_blocked_flags(YardGraph *g, const void *flags_base,
                           int64_t flags_stride_bytes, int32_t m_edges);

/* Batch set/clear canonical edge ids: values[i] is 0 (open) or 1 (blocked). */
int yard_apply_edge_ops(YardGraph *g, const int32_t *edge_ids,
                         const uint8_t *values, int32_t k);

/*
 * Single paired solve with full path reconstruction.
 *   forbid_edge : canonical edge id that must not be used (-1 = none).
 *   out         : scalar leg result.
 *   path_nodes/path_edges : caller buffers of capacity path_cap (>= n_nodes).
 *   path_len    : receives number of edges (= nnodes-1) when non-NULL.
 * Returns YARD_OK / YARD_NO_ROUTE / YARD_BAD_ARG / YARD_OVERFLOW.
 */
int yard_solve_one(YardGraph *g, int32_t src, int32_t dst,
                   int32_t forbid_edge, YardLeg *out,
                   int32_t *path_nodes, int32_t *path_edges,
                   int32_t path_cap, int32_t *path_len);

/*
 * Scalar batch: for every query i solve the primary (forbid=-1) and the
 * backup (forbid = primary.first_edge when the primary has an edge).
 * Query arrays are int32 with explicit byte strides.  Outputs are contiguous
 * YardLeg arrays of length q.  No path sequences are produced (hot path).
 */
int yard_solve_pairs_batch(YardGraph *g, int32_t q,
                           const void *qsrc_base, int64_t qsrc_stride_bytes,
                           const void *qdst_base, int64_t qdst_stride_bytes,
                           YardLeg *primary_out, YardLeg *backup_out);

/* Diagnostics / introspection. */
int32_t yard_node_count(const YardGraph *g);
int32_t yard_edge_count(const YardGraph *g);
/* Peak-ish scratch bytes allocated by the graph (CSR + work arrays). */
int64_t yard_graph_bytes(const YardGraph *g);

/* Optional hot-path counters (reset/dump to stderr). */
void yard_profile_reset(YardGraph *g);
void yard_profile_dump(const YardGraph *g);

/* Compile-time/run-time version string. */
const char *yard_core_version(void);

#ifdef __cplusplus
}
#endif

#endif /* YARD_CORE_H */
