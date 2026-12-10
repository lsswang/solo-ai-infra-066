/*
 * yard_core.c — native routing core implementation (C11, single thread).
 * See yard_core.h for the contract and tie-break semantics.
 *
 * Dijkstra uses a monotone 64-bit radix heap (integer keys, lazy stale
 * entries) which is near-linear for the large positive integer weights used
 * by the yard network.  All distance accumulation is int64 with __int128
 * overflow guarding.
 */
#include "yard_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define YARD_VERSION "1.0.0-native"
#define YARD_INF INT64_MAX
#define RADIX_BUCKETS 65

struct YardGraph {
    int32_t n;
    int32_t m;

    /* Compact CSR adjacency: slots [off[u], off[u+1]). */
    int32_t *off;          /* n + 1 */
    int32_t *to;           /* m slots: destination node */
    int64_t *w;            /* m slots: weight */
    int32_t *eid;          /* m slots: canonical edge id */
    uint8_t *slot_blocked; /* m slots: closed flag in CSR slot order */

    int32_t *rank;         /* n: alphabetical ordinal per node */
    uint8_t *blocked;     /* m: 1 = closed, indexed by canonical edge id */

    /* Per-solve Dijkstra state (reused; calls are serial). */
    int64_t *dist;
    int32_t *parent;      /* predecessor node, -1 = none */
    int32_t *pedge;       /* edge id from parent -> node, -1 at root */

    /* Radix heap entry storage, capacity m + 1. */
    int64_t *rh_key;
    int32_t *rh_node;
    int32_t *rh_next;
    int32_t rh_head[RADIX_BUCKETS];
    int32_t rh_count;
    uint64_t rh_last;

    /* Tie-compare / reconstruction chains (capacity n+2). */
    int32_t *ca_node;
    int32_t *ca_edge;
    int32_t *cb_node;
    int32_t *cb_edge;

    /* Optional profiling counters. */
    int64_t prof_solves;
    int64_t prof_scans;
    int64_t prof_strict;
    int64_t prof_equal;
    int64_t prof_tie_calls;
    int64_t prof_tie_nodes;
    int64_t prof_pops;
    int64_t prof_pushes;
    int64_t prof_redist;

    int64_t alloc_bytes;
};

static inline int32_t load_i32(const void *base, int64_t stride_bytes,
                                int64_t idx) {
    const char *p = (const char *)base + idx * stride_bytes;
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int64_t load_i64(const void *base, int64_t stride_bytes,
                               int64_t idx) {
    const char *p = (const char *)base + idx * stride_bytes;
    int64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint8_t load_u8(const void *base, int64_t stride_bytes,
                              int64_t idx) {
    const char *p = (const char *)base + idx * stride_bytes;
    return (uint8_t)(*p);
}

const char *yard_core_version(void) { return YARD_VERSION; }

void yard_profile_reset(YardGraph *g) {
    if (!g) return;
    g->prof_solves = g->prof_scans = g->prof_strict = 0;
    g->prof_equal = g->prof_tie_calls = g->prof_tie_nodes = 0;
    g->prof_pops = g->prof_pushes = g->prof_redist = 0;
}

void yard_profile_dump(const YardGraph *g) {
    if (!g) return;
    fprintf(stderr,
            "[yard-profile] solves=%lld scans=%lld strict=%lld equal=%lld "
            "tie_calls=%lld tie_nodes=%lld extract=%lld push=%lld redist=%lld "
            "scans/solve=%.1f\n",
            (long long)g->prof_solves, (long long)g->prof_scans,
            (long long)g->prof_strict, (long long)g->prof_equal,
            (long long)g->prof_tie_calls, (long long)g->prof_tie_nodes,
            (long long)g->prof_pops, (long long)g->prof_pushes,
            (long long)g->prof_redist,
            g->prof_solves ? (double)g->prof_scans / g->prof_solves : 0.0);
}

int32_t yard_node_count(const YardGraph *g) { return g ? g->n : 0; }
int32_t yard_edge_count(const YardGraph *g) { return g ? g->m : 0; }
int64_t yard_graph_bytes(const YardGraph *g) { return g ? g->alloc_bytes : 0; }

/* Rebuild slot-order closed flags from canonical edge flags. */
static void rebuild_slot_blocked(YardGraph *g) {
    for (int32_t slot = 0; slot < g->m; slot++)
        g->slot_blocked[slot] = g->blocked[g->eid[slot]];
}

YardGraph *yard_graph_new(int32_t n, int32_t m,
                           const void *src_base, int64_t src_stride,
                           const void *dst_base, int64_t dst_stride,
                           const void *w_base, int64_t w_stride,
                           const void *rank_base, int64_t rank_stride) {
    if (n <= 0 || m <= 0 || !src_base || !dst_base || !w_base)
        return NULL;

    YardGraph *g = (YardGraph *)calloc(1, sizeof(YardGraph));
    if (!g) return NULL;
    g->n = n;
    g->m = m;

    g->off = (int32_t *)calloc((size_t)n + 1, sizeof(int32_t));
    g->to = (int32_t *)malloc((size_t)m * sizeof(int32_t));
    g->w = (int64_t *)malloc((size_t)m * sizeof(int64_t));
    g->eid = (int32_t *)malloc((size_t)m * sizeof(int32_t));
    g->slot_blocked = (uint8_t *)calloc((size_t)m, sizeof(uint8_t));
    g->rank = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    g->blocked = (uint8_t *)calloc((size_t)m, sizeof(uint8_t));
    g->dist = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    g->parent = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    g->pedge = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    g->rh_key = (int64_t *)malloc((size_t)(m + 1) * sizeof(int64_t));
    g->rh_node = (int32_t *)malloc((size_t)(m + 1) * sizeof(int32_t));
    g->rh_next = (int32_t *)malloc((size_t)(m + 1) * sizeof(int32_t));
    g->ca_node = (int32_t *)malloc(((size_t)n + 2) * sizeof(int32_t));
    g->ca_edge = (int32_t *)malloc(((size_t)n + 2) * sizeof(int32_t));
    g->cb_node = (int32_t *)malloc(((size_t)n + 2) * sizeof(int32_t));
    g->cb_edge = (int32_t *)malloc(((size_t)n + 2) * sizeof(int32_t));

    if (!g->off || !g->to || !g->w || !g->eid || !g->slot_blocked ||
        !g->rank || !g->blocked || !g->dist || !g->parent || !g->pedge ||
        !g->rh_key || !g->rh_node || !g->rh_next ||
        !g->ca_node || !g->ca_edge || !g->cb_node || !g->cb_edge) {
        yard_graph_free(g);
        return NULL;
    }

    g->alloc_bytes =
        (int64_t)((size_t)(n + 1) * sizeof(int32_t) +
                  (size_t)m * (2 * sizeof(int32_t) + sizeof(int64_t) + 1) +
                  (size_t)n * (3 * sizeof(int32_t) + sizeof(int64_t)) +
                  (size_t)(m + 1) * (sizeof(int64_t) + 2 * sizeof(int32_t)) +
                  (size_t)(2 * (n + 2)) * (2 * sizeof(int32_t)) +
                  (size_t)m);

    /* Validate endpoints/weights and count outgoing degrees. */
    for (int32_t i = 0; i < m; i++) {
        int32_t s = load_i32(src_base, src_stride, i);
        int32_t t = load_i32(dst_base, dst_stride, i);
        int64_t wv = load_i64(w_base, w_stride, i);
        if (s < 0 || s >= n || t < 0 || t >= n || wv <= 0) {
            yard_graph_free(g);
            return NULL;
        }
        g->off[s + 1]++;
    }

    /* Prefix sums -> CSR row offsets. */
    for (int32_t i = 1; i <= n; i++)
        g->off[i] += g->off[i - 1];

    int32_t *cursor = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!cursor) {
        yard_graph_free(g);
        return NULL;
    }
    memcpy(cursor, g->off, (size_t)n * sizeof(int32_t));

    for (int32_t i = 0; i < m; i++) {
        int32_t s = load_i32(src_base, src_stride, i);
        int32_t t = load_i32(dst_base, dst_stride, i);
        int64_t wv = load_i64(w_base, w_stride, i);
        int32_t slot = cursor[s]++;
        g->to[slot] = t;
        g->w[slot] = wv;
        g->eid[slot] = i;
    }
    free(cursor);
    rebuild_slot_blocked(g);

    /* Alphabetical ordinal rank (default: node id order). */
    for (int32_t i = 0; i < n; i++) {
        if (rank_base)
            g->rank[i] = load_i32(rank_base, rank_stride, i);
        else
            g->rank[i] = i;
        if (g->rank[i] < 0 || g->rank[i] >= n) {
            yard_graph_free(g);
            return NULL;
        }
    }

    return g;
}

void yard_graph_free(YardGraph *g) {
    if (!g) return;
    free(g->off);
    free(g->to);
    free(g->w);
    free(g->eid);
    free(g->slot_blocked);
    free(g->rank);
    free(g->blocked);
    free(g->dist);
    free(g->parent);
    free(g->pedge);
    free(g->rh_key);
    free(g->rh_node);
    free(g->rh_next);
    free(g->ca_node);
    free(g->ca_edge);
    free(g->cb_node);
    free(g->cb_edge);
    free(g);
}

int yard_set_blocked_flags(YardGraph *g, const void *flags_base,
                           int64_t flags_stride, int32_t m_edges) {
    if (!g || !flags_base || m_edges != g->m) return YARD_BAD_ARG;
    for (int32_t i = 0; i < m_edges; i++)
        g->blocked[i] = load_u8(flags_base, flags_stride, i) ? 1 : 0;
    rebuild_slot_blocked(g);
    return YARD_OK;
}

int yard_apply_edge_ops(YardGraph *g, const int32_t *edge_ids,
                         const uint8_t *values, int32_t k) {
    if (!g || !edge_ids || !values || k < 0) return YARD_BAD_ARG;
    for (int32_t i = 0; i < k; i++) {
        int32_t e = edge_ids[i];
        if (e < 0 || e >= g->m) return YARD_BAD_ARG;
        g->blocked[e] = values[i] ? 1 : 0;
    }
    rebuild_slot_blocked(g);
    return YARD_OK;
}

/* ----------------------------- radix heap ------------------------------- */

static inline int radix_bucket(uint64_t key, uint64_t last) {
    uint64_t x = key ^ last;
    if (x == 0) return 0;
    return RADIX_BUCKETS - 1 - __builtin_clzll(x); /* bit length - 1 in 0..63 */
}

static void rh_init(YardGraph *g) {
    for (int b = 0; b < RADIX_BUCKETS; b++) g->rh_head[b] = -1;
    g->rh_count = 0;
    g->rh_last = 0;
}

static void rh_push(YardGraph *g, int64_t key, int32_t node) {
    int32_t idx = g->rh_count++;
    g->rh_key[idx] = key;
    g->rh_node[idx] = node;
    int b = radix_bucket((uint64_t)key, g->rh_last);
    g->rh_next[idx] = g->rh_head[b];
    g->rh_head[b] = idx;
    g->prof_pushes++;
}

/*
 * Extract the minimum (key, node).  Returns 1 and fills out_key/out_node,
 * or 0 if the heap is empty.  Stale entries are NOT filtered here; the
 * caller compares key against dist[node].
 */
static int rh_pop_min(YardGraph *g, int64_t *out_key, int32_t *out_node) {
    for (;;) {
        int i = 0;
        while (i < RADIX_BUCKETS && g->rh_head[i] == -1) i++;
        if (i == RADIX_BUCKETS) return 0;

        if (i > 0) {
            /* Find the minimum key in the first non-empty bucket. */
            int32_t idx = g->rh_head[i];
            uint64_t m = (uint64_t)g->rh_key[idx];
            for (int32_t p = g->rh_next[idx]; p != -1; p = g->rh_next[p]) {
                uint64_t k = (uint64_t)g->rh_key[p];
                if (k < m) m = k;
            }
            g->rh_last = m;
            /* Redistribute the whole bucket by the new last. */
            int32_t list = g->rh_head[i];
            g->rh_head[i] = -1;
            int32_t p = list;
            while (p != -1) {
                int32_t nxt = g->rh_next[p];
                int b = radix_bucket((uint64_t)g->rh_key[p], g->rh_last);
                g->rh_next[p] = g->rh_head[b];
                g->rh_head[b] = p;
                p = nxt;
                g->prof_redist++;
            }
            continue;
        }

        /* Bucket 0 holds keys equal to rh_last; pop its head. */
        int32_t e = g->rh_head[0];
        g->rh_head[0] = g->rh_next[e];
        *out_key = g->rh_key[e];
        *out_node = g->rh_node[e];
        g->prof_pops++;
        return 1;
    }
}

/*
 * Deterministic tie comparison for two equal-cost paths ending at v.
 * Candidate path:  ... -> cand_u ->(cand_edge)-> v ; incumbent is the
 * current parent chain of v.  Returns -1 candidate lex-smaller, +1 incumbent
 * smaller, 0 identical.  Lex key = alphabetical-rank node sequence from the
 * source, then canonical edge-id sequence (parallel-edge fallback).
 */
static int compare_tie(YardGraph *g, int32_t cand_u, int32_t cand_edge,
                      int32_t v) {
    int32_t cn = 0;
    int32_t ce = 0;
    g->ca_node[cn++] = v;
    g->ca_edge[ce++] = cand_edge;
    int32_t cur = cand_u;
    g->ca_node[cn++] = cur;
    while (g->parent[cur] != -1) {
        int32_t p = g->parent[cur];
        g->ca_node[cn++] = p;
        int32_t e = g->pedge[cur];
        if (e >= 0) g->ca_edge[ce++] = e;
        cur = p;
    }

    int32_t in = 0;
    int32_t ie = 0;
    g->cb_node[in++] = v;
    g->cb_edge[ie++] = g->pedge[v];
    cur = g->parent[v];
    while (cur != -1) {
        g->cb_node[in++] = cur;
        int32_t e = g->pedge[cur];
        if (e >= 0) g->cb_edge[ie++] = e;
        cur = g->parent[cur];
    }

    g->prof_tie_calls++;
    g->prof_tie_nodes += (int64_t)(cn + in + ce + ie);
    int32_t kmax = cn < in ? cn : in;
    for (int32_t k = 0; k < kmax; k++) {
        int32_t a = g->ca_node[cn - 1 - k];
        int32_t b = g->cb_node[in - 1 - k];
        int32_t ra = g->rank[a];
        int32_t rb = g->rank[b];
        if (ra != rb) return ra < rb ? -1 : +1;
    }
    if (cn != in) return cn < in ? -1 : +1;

    int32_t emax = ce < ie ? ce : ie;
    for (int32_t k = 0; k < emax; k++) {
        int32_t a = g->ca_edge[ce - 1 - k];
        int32_t b = g->cb_edge[ie - 1 - k];
        if (a != b) return a < b ? -1 : +1;
    }
    if (ce != ie) return ce < ie ? -1 : +1;
    return 0;
}

/*
 * Run one Dijkstra search.  On YARD_OK fills out_*; if pnodes/pedges are
 * non-NULL the full forward path is written (capacity path_cap).
 */
static int dijkstra(YardGraph *g, int32_t src, int32_t dst,
                    int32_t forbid_edge, YardLeg *out,
                    int32_t *pnodes, int32_t *pedges,
                    int32_t path_cap, int32_t *path_len_out) {
    const int32_t n = g->n;
    g->prof_solves++;

    for (int32_t i = 0; i < n; i++) {
        g->dist[i] = YARD_INF;
        g->parent[i] = -1;
        g->pedge[i] = -1;
    }
    rh_init(g);

    g->dist[src] = 0;
    rh_push(g, 0, src);

    for (;;) {
        int64_t dkey;
        int32_t u;
        if (!rh_pop_min(g, &dkey, &u)) break;
        if (dkey != g->dist[u]) continue; /* stale improvement entry */

        if (u == dst) break; /* shortest distance + lex tie final for dst */

        int64_t du = g->dist[u];
        int32_t lo = g->off[u];
        int32_t hi = g->off[u + 1];
        for (int32_t slot = lo; slot < hi; slot++) {
            g->prof_scans++;
            if (g->slot_blocked[slot]) continue;
            int32_t e = g->eid[slot];
            if (e == forbid_edge) continue;
            int32_t v = g->to[slot];
            int64_t wv = g->w[slot];

            __int128 nd128 = (__int128)du + (__int128)wv;
            if (nd128 > (__int128)YARD_INF) return YARD_OVERFLOW;
            int64_t nd = (int64_t)nd128;

            if (nd < g->dist[v]) {
                g->prof_strict++;
                g->dist[v] = nd;
                g->parent[v] = u;
                g->pedge[v] = e;
                rh_push(g, nd, v);
            } else if (nd == g->dist[v]) {
                g->prof_equal++;
                /* Deterministic equal-cost alphabetical tie-break. */
                int cmp = compare_tie(g, u, e, v);
                if (cmp < 0) {
                    g->parent[v] = u;
                    g->pedge[v] = e;
                    /* distance unchanged; no new heap entry needed */
                }
            }
        }
    }

    if (g->dist[dst] == YARD_INF) {
        out->cost = 0;
        out->status = YARD_NO_ROUTE;
        out->first_edge = -1;
        out->nnodes = 0;
        out->reserved = 0;
        if (path_len_out) *path_len_out = 0;
        return YARD_NO_ROUTE;
    }

    /* Count / reconstruct forward path. */
    int32_t bn = 0;
    int32_t cur = dst;
    g->ca_node[bn++] = cur;
    while (g->parent[cur] != -1) {
        cur = g->parent[cur];
        g->ca_node[bn++] = cur;
    }
    int32_t ne = bn - 1;
    if (pnodes && pedges) {
        if (path_cap < bn) return YARD_BAD_ARG;
        for (int32_t k = 0; k < bn; k++)
            pnodes[k] = g->ca_node[bn - 1 - k];
        int32_t be = 0;
        cur = dst;
        g->ca_edge[be++] = g->pedge[dst];
        while (g->parent[cur] != -1) {
            cur = g->parent[cur];
            if (g->pedge[cur] >= 0) g->ca_edge[be++] = g->pedge[cur];
        }
        for (int32_t k = 0; k < ne; k++)
            pedges[k] = g->ca_edge[ne - 1 - k];
    }

    int32_t first_edge = -1;
    if (ne > 0) {
        /* First forward edge = pedge of the node whose parent is src. */
        cur = dst;
        first_edge = g->pedge[dst];
        while (g->parent[cur] != src && g->parent[cur] != -1) {
            cur = g->parent[cur];
            first_edge = g->pedge[cur];
        }
    }

    out->cost = g->dist[dst];
    out->status = YARD_OK;
    out->first_edge = first_edge;
    out->nnodes = bn;
    out->reserved = 0;
    if (path_len_out) *path_len_out = ne;
    return YARD_OK;
}

int yard_solve_one(YardGraph *g, int32_t src, int32_t dst,
                   int32_t forbid_edge, YardLeg *out,
                   int32_t *path_nodes, int32_t *path_edges,
                   int32_t path_cap, int32_t *path_len) {
    if (!g || !out || src < 0 || src >= g->n || dst < 0 || dst >= g->n)
        return YARD_BAD_ARG;
    if (forbid_edge < -1 || forbid_edge >= g->m) return YARD_BAD_ARG;
    if (path_nodes && path_edges && path_cap < g->n + 1) return YARD_BAD_ARG;
    return dijkstra(g, src, dst, forbid_edge, out, path_nodes, path_edges,
                    path_cap, path_len);
}

int yard_solve_pairs_batch(YardGraph *g, int32_t q,
                           const void *qsrc_base, int64_t qsrc_stride,
                           const void *qdst_base, int64_t qdst_stride,
                           YardLeg *primary_out, YardLeg *backup_out) {
    if (!g || q < 0 || !qsrc_base || !qdst_base || !primary_out ||
        !backup_out)
        return YARD_BAD_ARG;
    if (q == 0) return YARD_OK;

    for (int32_t i = 0; i < q; i++) {
        int32_t s = load_i32(qsrc_base, qsrc_stride, i);
        int32_t d = load_i32(qdst_base, qdst_stride, i);
        if (s < 0 || s >= g->n || d < 0 || d >= g->n) return YARD_BAD_ARG;

        YardLeg *p = &primary_out[i];
        int rc = dijkstra(g, s, d, -1, p, NULL, NULL, 0, NULL);
        if (rc == YARD_OVERFLOW) return YARD_OVERFLOW;

        int32_t forbid = -1;
        if (p->status == YARD_OK && p->nnodes >= 2)
            forbid = p->first_edge;

        YardLeg *b = &backup_out[i];
        if (p->status != YARD_OK) {
            b->cost = 0;
            b->status = YARD_NO_ROUTE;
            b->first_edge = -1;
            b->nnodes = 0;
            b->reserved = 0;
            continue;
        }
        int rc2 = dijkstra(g, s, d, forbid, b, NULL, NULL, 0, NULL);
        if (rc2 == YARD_OVERFLOW) return YARD_OVERFLOW;
        if (b->status == YARD_NO_ROUTE)
            b->status = YARD_NO_BACKUP; /* primary exists, detour absent */
    }
    return YARD_OK;
}
