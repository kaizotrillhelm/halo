# SPDX-License-Identifier: LicenseRef-Halo-License
"""Fused C99 Parquet Snappy decoder, zero-copy Awkward bridge, and fast Arrow IPC BFD writer."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import struct
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.env import env_pinned

_AK = importlib.import_module("awkward") if importlib.util.find_spec("awkward") else None
_GT = importlib.import_module("gigatoken") if importlib.util.find_spec("gigatoken") else None
logger = logging.getLogger(__name__)

_fused_lock = threading.Lock()
_fused_state: dict[str, ctypes.CDLL | None] = {}

_O200K_P = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_TEKKEN_P = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN_P = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_ALLOWED_PATS = frozenset(
    {
        _O200K_P,
        _TEKKEN_P,
        _QWEN_P,
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    }
)

# Static 824-byte Arrow IPC Schema + RecordBatch templates (verified against build_packed_hf_arrow_schema).
_IPC_TMPL_HEX = {
    False: (
        "ffffffff100200001000000000000a000e000600050008000a0000000001040010000000"
        "00000a000c000000040008000a000000f800000004000000010000000c00000008000c00"
        "0400080008000000cc00000004000000bc0000007b22696e666f223a207b226665617475"
        "726573223a207b22696e7075745f696473223a207b2266656174757265223a207b226474"
        "797065223a2022696e743332222c20225f74797065223a202256616c7565227d2c20225f"
        "74797065223a20224c697374227d2c20227365715f6c656e67746873223a207b22666561"
        "74757265223a207b226474797065223a2022696e743332222c20225f74797065223a2022"
        "56616c7565227d2c20225f74797065223a20224c697374227d7d7d7d000000000b000000"
        "68756767696e6766616365000200000068000000040000006cffffff0000010c14000000"
        "200000000400000001000000180000000b0000007365715f6c656e6774687300a0ffffff"
        "9cffffff0000010210000000180000000400000000000000040000006974656d00000000"
        "8cffffff0000000120000000ccffffff0000010c14000000240000000400000001000000"
        "2c00000009000000696e7075745f69647300000004000400040000001000140008000600"
        "07000c000000100010000000000001021000000020000000040000000000000004000000"
        "6974656d0000000008000c000800070008000000000000012000000000000000"
        "ffffffff1801000014000000000000000c0016000600050008000c000c00000000030400"
        "18000000"
        "000000000000000000000a0018000c00040008000a0000009c00000010000000"
        "00000000000000000000000008000000" + "00" * 128 + "0000000004000000" + "00" * 64
    ),
    True: (
        "ffffffff100200001000000000000a000e000600050008000a0000000001040010000000"
        "00000a000c000000040008000a000000fc00000004000000010000000c00000008000c00"
        "0400080008000000d000000004000000c10000007b22696e666f223a207b226665617475"
        "726573223a207b22696e7075745f696473223a207b2266656174757265223a207b226474"
        "797065223a2022696e743332222c20225f74797065223a202256616c7565227d2c20225f"
        "74797065223a20224c617267654c697374227d2c20227365715f6c656e67746873223a20"
        "7b2266656174757265223a207b226474797065223a2022696e743332222c20225f747970"
        "65223a202256616c7565227d2c20225f74797065223a20224c697374227d7d7d7d000000"
        "0b00000068756767696e6766616365000200000068000000040000006cffffff0000010c"
        "14000000200000000400000001000000180000000b0000007365715f6c656e6774687300"
        "a0ffffff9cffffff0000010210000000180000000400000000000000040000006974656d"
        "000000008cffffff0000000120000000ccffffff00000115140000002400000004000000"
        "010000002c00000009000000696e7075745f696473000000040004000400000010001400"
        "0800060007000c0000001000100000000000010210000000200000000400000000000000"
        "040000006974656d0000000008000c0008000700080000000000000120000000"
        "ffffffff1801000014000000000000000c0016000600050008000c000c00000000030400"
        "18000000"
        "000000000000000000000a0018000c00040008000a0000009c00000010000000"
        "00000000000000000000000008000000" + "00" * 128 + "0000000004000000" + "00" * 64
    ),
}

_IPC_PREFIX_BYTES = {k: bytes.fromhex(v) for k, v in _IPC_TMPL_HEX.items()}

_C99_FUSED_SRC = r"""
#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef MADV_POPULATE_READ
#define H_PREF(a, n) madvise((void *)(a), (n), MADV_POPULATE_READ)
#else
#define H_PREF(a, n) madvise((void *)(a), (n), MADV_WILLNEED)
#endif

static inline void prefault_ro(const void *p, size_t n) {
    if (p && n >= 65536u) {
        uintptr_t a = (uintptr_t)p & ~4095ULL;
        H_PREF(a, n + ((uintptr_t)p - a));
    }
}

enum { RING_B = 2u << 20, RING_S = (2u << 20) + 4352u, PAD64 = 64u };
static volatile char g_lk = 0;
static uint8_t *g_rg = NULL;
static size_t g_rc = 0;

void *acquire_slab_64(size_t s) {
    void *p = NULL;
    size_t al = s >= 8192u ? 32768u : 64u, sz = s < 64u ? 64u : ((s + 63u) & ~63ULL);
    return posix_memalign(&p, al, sz) ? NULL : p;
}
void release_slab_64(void *p) { free(p); }

static uint8_t *get_rings(int32_t nt) {
    size_t nd = (size_t)nt * RING_S;
    while (__atomic_test_and_set(&g_lk, __ATOMIC_ACQUIRE)) {}
    if (g_rc < nd) {
        void *p = NULL;
        if (!posix_memalign(&p, 32768u, nd) && p) {
            free(g_rg);
            g_rg = (uint8_t *)p;
            g_rc = nd;
        }
    }
    uint8_t *r = g_rc >= nd ? g_rg : NULL;
    __atomic_clear(&g_lk, __ATOMIC_RELEASE);
    return r;
}

static int pw_all(int fd, const void *b, size_t n, int64_t o) {
    for (const uint8_t *p = (const uint8_t *)b; n > 0;) {
        ssize_t w = pwrite(fd, p, n, (off_t)o);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += w; o += w; n -= (size_t)w;
    }
    return 0;
}

/* ---------------- JSON Skeleton Scanner ---------------- */
static size_t fnd_box(const uint8_t *r, size_t n, size_t st, const char *k, size_t kl, uint8_t op, uint8_t cl, size_t *o0) {
    size_t p = st;
    for (; p + kl < n;) {
        const uint8_t *h = (const uint8_t *)memchr(r + p, '"', n - p);
        if (!h) return 0;
        p = (size_t)(h - r);
        if (p + kl < n && !memcmp(r + p, k, kl)) {
            size_t q = p + kl;
            while (q < n && (r[q] == ' ' || r[q] == '\t' || r[q] == '\r' || r[q] == '\n')) q++;
            if (q < n && r[q] == ':') {
                p = q + 1u;
                while (p < n && r[p] != op) p++;
                if (p >= n) return 0;
                *o0 = p;
                int32_t d = 0, ins = 0;
                for (; p < n; p++) {
                    uint8_t c = r[p];
                    if (ins) {
                        if (c == '\\') p++;
                        else if (c == '"') ins = 0;
                    } else if (c == '"') ins = 1;
                    else if (c == op) d++;
                    else if (c == cl && --d == 0) return p + 1u;
                }
                return 0;
            }
        }
        p++;
    }
    return 0;
}

int32_t locate_vm_c99(const uint8_t *r, size_t n, size_t *v0, size_t *v1, size_t *m0, size_t *m1) {
    size_t ms = 0;
    for (size_t p = 0; p + 7 < n;) {
        const uint8_t *h = (const uint8_t *)memchr(r + p, '"', n - p);
        if (!h) break;
        p = (size_t)(h - r);
        if (p + 7 < n && !memcmp(r + p, "\"model\"", 7)) { ms = p + 7u; break; }
        p++;
    }
    *v1 = fnd_box(r, n, ms, "\"vocab\"", 7, '{', '}', v0);
    *m1 = fnd_box(r, n, ms, "\"merges\"", 8, '[', ']', m0);
    return (*v1 && *m1) ? 0 : -1;
}

size_t minify_json_c99(const uint8_t *src, size_t n, uint8_t *dst) {
    size_t o = 0;
    int ins = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        if (ins) {
            dst[o++] = c;
            if (c == '\\' && i + 1u < n) { dst[o++] = src[++i]; }
            else if (c == '"') { ins = 0; }
        } else {
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
            dst[o++] = c;
            if (c == '"') ins = 1;
        }
    }
    return o;
}

/* ---------------- Radix-3 Parallel BFD Planner & Arrow IPC Scatter ---------------- */
typedef struct { uint64_t l0, l1[32], l2[2048]; } Radix3;
static inline void r3_set(Radix3 *t, int32_t cap) {
    uint32_t c = (uint32_t)(cap - 1);
    t->l2[c >> 6] |= 1ULL << (c & 63u);
    t->l1[c >> 12] |= 1ULL << ((c >> 6) & 63u);
    t->l0 |= 1ULL << (c >> 12);
}
static inline void r3_clr(Radix3 *t, int32_t cap) {
    uint32_t c = (uint32_t)(cap - 1), i2 = c >> 6, i1 = c >> 12;
    if (!(t->l2[i2] &= ~(1ULL << (c & 63u))) && !(t->l1[i1] &= ~(1ULL << (i2 & 63u))))
        t->l0 &= ~(1ULL << i1);
}
static inline int32_t r3_fnd(const Radix3 *t, int32_t need, int32_t sl) {
    if (need >= sl) return sl;
    uint32_t c = (uint32_t)(need - 1), i2 = c >> 6, i1 = c >> 12, nb = (i2 & 63u) + 1u;
    uint64_t m2 = t->l2[i2] & (~0ULL << (c & 63u)), m1 = nb < 64u ? (t->l1[i1] & (~0ULL << nb)) : 0ULL, m0;
    if (m2) return (int32_t)((i2 << 6) + (uint32_t)__builtin_ctzll(m2) + 1u);
    if (m1) { uint32_t h = (i1 << 6) + (uint32_t)__builtin_ctzll(m1); return (int32_t)((h << 6) + (uint32_t)__builtin_ctzll(t->l2[h]) + 1u); }
    if (!(m0 = (i1 + 1u < 32u) ? (t->l0 & (~0ULL << (i1 + 1u))) : 0ULL)) return sl;
    uint32_t h1 = (uint32_t)__builtin_ctzll(m0), h2 = (h1 << 6) + (uint32_t)__builtin_ctzll(t->l1[h1]);
    return (int32_t)((h2 << 6) + (uint32_t)__builtin_ctzll(t->l2[h2]) + 1u);
}

static int32_t compact_i32(const int32_t *raw, int32_t n, int32_t *out) {
    int32_t k = 0;
    for (int32_t i = 0; i < n; i++) if (raw[i]) out[k++] = raw[i];
    return k;
}

typedef struct {
    const int64_t *so; const int32_t *vi;
    int32_t nv, br, sl, ae, nb, *bb, *bi, **po, **pb, **pl;
    int64_t *bt; volatile int32_t nx, er;
} PCtx;

static void *plan_w(void *arg) {
    PCtx *x = (PCtx *)arg;
    int32_t sl = x->sl, br = x->br, b2 = br + 2;
    size_t hb = (((size_t)(sl > br ? sl : br) + 4u) * 4u + 63u) & ~63ULL, rb = (sizeof(Radix3) + 63u) & ~63ULL;
    uint8_t *ws = (uint8_t *)acquire_slab_64(rb + hb * 3u + 4u * PAD64 + (size_t)b2 * 20u + 256u);
    if (!ws) { __atomic_store_n(&x->er, -1, __ATOMIC_RELEASE); return NULL; }
    Radix3 *rt = (Radix3 *)ws;
    int32_t *hd = (int32_t *)(ws + rb + PAD64), *tl = (int32_t *)((uint8_t *)hd + hb + PAD64);
    int32_t *ct = (int32_t *)((uint8_t *)tl + hb + PAD64), *ln = (int32_t *)((uint8_t *)ct + hb + PAD64);
    int32_t *si = ln + b2, *nx = si + b2, *ib = nx + b2, *dg = ib + b2;
    memset(rt, 0, sizeof(Radix3));
    memset(hd, 0xFF, ((size_t)sl + 1u) * 4u);
    while (!__atomic_load_n(&x->er, __ATOMIC_RELAXED)) {
        int32_t b = __atomic_fetch_add(&x->nx, 1, __ATOMIC_RELAXED);
        if (b >= x->nb) break;
        int32_t d0 = b * br, n = x->nv - d0 > br ? br : x->nv - d0, mx = 0, nb = 0, ac = 0;
        int64_t nt = 0;
        for (int32_t i = 0; i < n; i++) {
            int32_t id = x->vi[d0 + i] - 1;
            int64_t rl = x->so[id + 1] - x->so[id], el = rl + (rl < sl ? x->ae : 0);
            int32_t cl = (int32_t)(el > sl ? sl : el);
            ln[i] = cl;
            if (cl > mx) mx = cl;
        }
        memset(ct, 0, ((size_t)mx + 2u) * 4u);
        for (int32_t i = 0; i < n; i++) ct[ln[i]]++;
        for (int32_t l = mx; l >= 1; l--) { int32_t c = ct[l]; ct[l] = ac; ac += c; }
        for (int32_t i = 0; i < n; i++) si[ct[ln[i]]++] = i;
        memset(dg, 0, ((size_t)n + 1u) * 4u);
        for (int32_t s = 0; s < n; s++) {
            int32_t oi = si[s], dl = ln[oi], sp = r3_fnd(rt, dl, sl), id = sp < sl ? hd[sp] : nb++;
            if (sp < sl && (hd[sp] = nx[id]) < 0) r3_clr(rt, sp);
            ib[s] = id; dg[id]++; nt += dl;
            if (sp - dl > 0) {
                int32_t rm = sp - dl; nx[id] = -1;
                if (hd[rm] < 0) { hd[rm] = tl[rm] = id; r3_set(rt, rm); }
                else { nx[tl[rm]] = id; tl[rm] = id; }
            }
        }
        for (uint64_t m0 = rt->l0; m0; m0 &= m0 - 1ULL) {
            uint32_t i1 = (uint32_t)__builtin_ctzll(m0); uint64_t m1 = rt->l1[i1]; rt->l1[i1] = 0ULL;
            for (; m1; m1 &= m1 - 1ULL) {
                uint32_t i2 = (i1 << 6) + (uint32_t)__builtin_ctzll(m1); uint64_t m2 = rt->l2[i2]; rt->l2[i2] = 0ULL;
                for (; m2; m2 &= m2 - 1ULL) hd[(i2 << 6) + (uint32_t)__builtin_ctzll(m2) + 1u] = -1;
            }
        }
        rt->l0 = 0ULL;
        int32_t *od = (int32_t *)malloc(((size_t)n + 1u) * 4u), *ol = (int32_t *)malloc(((size_t)n + 1u) * 4u);
        int32_t *bs = (int32_t *)malloc(((size_t)nb + 1u) * 4u);
        if (!od || !ol || !bs) { free(od); free(ol); free(bs); __atomic_store_n(&x->er, -2, __ATOMIC_RELEASE); break; }
        for (int32_t k = 0, s = 0; k < nb; k++) { bs[k] = s; int32_t c = dg[k]; dg[k] = s; s += c; }
        bs[nb] = n;
        for (int32_t s = 0; s < n; s++) ct[s] = dg[ib[s]]++;
        for (int32_t s = 0; s < n; s++) {
            int32_t oi = si[s], p = ct[s];
            od[p] = x->vi[d0 + oi] - 1; ol[p] = ln[oi];
        }
        x->bb[b] = nb; x->bt[b] = nt; x->bi[b] = n;
        x->po[b] = od; x->pb[b] = bs; x->pl[b] = ol;
    }
    release_slab_64(ws);
    return NULL;
}

typedef struct {
    const int32_t *st, *bbo, *bio, *bb; const int64_t *so, *bto;
    int32_t nb, eos, ul, fd, **po, **pb, **pl, *iv, *io32, *sv, *so32;
    int64_t fo, *io64; uint8_t *rg; volatile int32_t nx, er;
} SCtx;
typedef struct { SCtx *x; int32_t tid; } SArg;

static void *scat_w(void *va) {
    SArg *a = (SArg *)va; SCtx *x = a->x;
    int32_t *rg = x->rg ? (int32_t *)(x->rg + (size_t)a->tid * RING_S) : NULL;
    size_t rc = RING_B >> 2;
    while (!__atomic_load_n(&x->er, __ATOMIC_RELAXED)) {
        int32_t b = __atomic_fetch_add(&x->nx, 1, __ATOMIC_RELAXED);
        if (b >= x->nb) break;
        int32_t nb = x->bb[b];
        if (!nb) continue;
        int32_t bb = x->bbo[b], ib = x->bio[b];
        int64_t tc = x->bto[b], fc = tc; size_t ru = 0;
        for (int32_t k = 0; k < nb; k++) {
            int32_t gb = bb + k, i0 = x->pb[b][k], i1 = x->pb[b][k + 1];
            if (x->ul) x->io64[gb] = tc; else x->io32[gb] = (int32_t)tc;
            x->so32[gb] = ib + i0;
            for (int32_t m = i0; m < i1; m++) {
                int32_t id = x->po[b][m], l = x->pl[b][m];
                x->sv[ib + m] = l;
                int64_t s0 = x->so[id], rl = x->so[id + 1] - s0;
                int32_t cp = rl < l ? (int32_t)rl : l, pe = cp < l;
                const int32_t *sp = x->st + s0;
                if (x->fd >= 0) {
                    for (int32_t rm = cp, of = 0; rm > 0;) {
                        if (ru == rc) {
                            if (pw_all(x->fd, rg, ru * 4u, x->fo + fc * 4LL)) { __atomic_store_n(&x->er, -9, __ATOMIC_RELEASE); break; }
                            fc += (int64_t)ru; ru = 0;
                        }
                        int32_t tk = (size_t)rm <= rc - ru ? rm : (int32_t)(rc - ru);
                        memcpy(rg + ru, sp + of, (size_t)tk * 4u);
                        ru += (size_t)tk; of += tk; rm -= tk;
                    }
                    if (pe) {
                        if (ru == rc) {
                            if (pw_all(x->fd, rg, ru * 4u, x->fo + fc * 4LL)) __atomic_store_n(&x->er, -9, __ATOMIC_RELEASE);
                            fc += (int64_t)ru; ru = 0;
                        }
                        rg[ru++] = x->eos;
                    }
                } else {
                    if (cp > 0) memcpy(x->iv + tc, sp, (size_t)cp * 4u);
                    if (pe) x->iv[tc + cp] = x->eos;
                }
                tc += l;
            }
        }
        if (x->fd >= 0 && ru > 0 && !__atomic_load_n(&x->er, __ATOMIC_RELAXED) && pw_all(x->fd, rg, ru * 4u, x->fo + fc * 4LL))
            __atomic_store_n(&x->er, -9, __ATOMIC_RELEASE);
        free(x->po[b]); free(x->pb[b]); free(x->pl[b]);
    }
    return NULL;
}

typedef struct { int32_t nv, tb, ti, ul; int64_t tt; void *iv, *io, *sv, *so; } BfdH;

void *plan_bfd_c99(const int64_t *so, int32_t nd, int32_t sl, int32_t br, int32_t ae, int32_t de, int32_t nt, int32_t sw, int32_t *st4, int64_t *ott) {
    (void)sw;
    if (sl < 1 || sl > 131072) return NULL;
    int32_t *raw = (int32_t *)acquire_slab_64(((size_t)nd + 16u) * 4u), *vi = (int32_t *)acquire_slab_64(((size_t)nd + 16u) * 4u);
    if (!raw || !vi) { release_slab_64(raw); release_slab_64(vi); return NULL; }
    for (int32_t i = 0; i < nd; i++) {
        int64_t rl = so[i + 1] - so[i];
        raw[i] = (!(de && !rl) && rl + ae > 0) ? (i + 1) : 0;
    }
    int32_t nv = compact_i32(raw, nd, vi);
    release_slab_64(raw);
    BfdH *h = (BfdH *)calloc(1u, sizeof(BfdH));
    if (!h) { release_slab_64(vi); return NULL; }
    h->nv = nv;
    int32_t nb = nv > 0 ? (nv + br - 1) / br : 0, *bb = (int32_t *)calloc((size_t)nb + 1u, 4u), *bi = (int32_t *)calloc((size_t)nb + 1u, 4u);
    int32_t w = nt < 1 ? 1 : (nt > 64 ? 64 : (nt > nb && nb > 0 ? nb : nt));
    int64_t *bt = (int64_t *)calloc((size_t)nb + 1u, 8u);
    int32_t **po = (int32_t **)calloc((size_t)nb + 1u, 8u), **pb = (int32_t **)calloc((size_t)nb + 1u, 8u), **pl = (int32_t **)calloc((size_t)nb + 1u, 8u);
    PCtx px = { so, vi, nv, br, sl, ae, nb, bb, bi, po, pb, pl, bt, 0, 0 };
    pthread_t th[64];
    if (nb > 0) {
        for (int32_t t = 1; t < w; t++) pthread_create(&th[t], NULL, plan_w, &px);
        plan_w(&px);
        for (int32_t t = 1; t < w; t++) pthread_join(th[t], NULL);
    }
    if (px.er) {
        for (int32_t b = 0; b < nb; b++) { free(po[b]); free(pb[b]); free(pl[b]); }
        free(bb); free(bi); free(bt); free(po); free(pb); free(pl); release_slab_64(vi); free(h);
        return NULL;
    }
    for (int32_t b = 0; b < nb; b++) { h->tb += bb[b]; h->tt += bt[b]; h->ti += bi[b]; }
    h->ul = h->tt >= 2147483647LL; h->iv = bb; h->io = bt; h->sv = bi;
    void **m = (void **)malloc(32u);
    m[0] = po; m[1] = pb; m[2] = pl; m[3] = (void *)(intptr_t)nb;
    h->so = m;
    release_slab_64(vi);
    st4[0] = h->nv; st4[1] = h->tb; st4[2] = h->ti; st4[3] = h->ul; *ott = h->tt;
    return h;
}

int32_t execute_bfd_scatter_c99(void *vh, const int32_t *st, const int64_t *so, int32_t eos, int32_t nt, int32_t sw, const char *apath, const void *hdr, int64_t hl, void **obufs) {
    (void)sw;
    BfdH *h = (BfdH *)vh;
    int32_t *bb = (int32_t *)h->iv, *bi = (int32_t *)h->sv, ul = h->ul, nv_h = h->nv;
    int64_t *bt = (int64_t *)h->io;
    void **m = (void **)h->so;
    int32_t **po = (int32_t **)m[0], **pb = (int32_t **)m[1], **pl = (int32_t **)m[2], nb = (int32_t)(intptr_t)m[3];
    free(m); free(h);
    if (hl < 0) {
        for (int32_t b = 0; b < nb; b++) { free(po[b]); free(pb[b]); free(pl[b]); }
        free(bb); free(bi); free(bt); free(po); free(pb); free(pl);
        return 0;
    }
    int fd = apath ? open(apath, O_CREAT | O_TRUNC | O_RDWR, 0666) : -1;
    int32_t *bbo = (int32_t *)malloc(((size_t)nb + 1u) * 4u), *bio = (int32_t *)malloc(((size_t)nb + 1u) * 4u), tb = 0, ti = 0;
    int64_t *bto = (int64_t *)malloc(((size_t)nb + 1u) * 8u), tt = 0;
    for (int32_t b = 0; b < nb; b++) { bbo[b] = tb; bto[b] = tt; bio[b] = ti; tb += bb[b]; tt += bt[b]; ti += bi[b]; }
    size_t iob = ((size_t)tb + 1u) * (ul ? 8u : 4u), ivo = (iob + 7u) & ~7u, ivb = (size_t)tt * 4u;
    size_t soo = ivo + ((ivb + 7u) & ~7u), sob = ((size_t)tb + 1u) * 4u, svo = soo + ((sob + 7u) & ~7u), svb = (size_t)ti * 4u, bdb = svo + ((svb + 7u) & ~7u);
    int32_t w = nt < 1 ? 1 : (nt > 64 ? 64 : (nt > nb && nb > 0 ? nb : nt));
    size_t total_file = apath ? ((size_t)hl + bdb + 8u) : 0u;
    uint8_t *mm = NULL;
    if (apath && fd >= 0 && total_file > 0u) {
        if (ftruncate(fd, (off_t)total_file) == 0) {
            void *p = mmap(NULL, total_file, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) mm = (uint8_t *)p;
        }
    }
    if (mm) {
        if (hl > 0) memcpy(mm, hdr, (size_t)hl);
        void *io = (void *)(mm + (size_t)hl);
        int32_t *iv = (int32_t *)(mm + (size_t)hl + ivo);
        int32_t *so32 = (int32_t *)(mm + (size_t)hl + soo);
        int32_t *sv = (int32_t *)(mm + (size_t)hl + svo);
        if (ul) ((int64_t *)io)[tb] = tt; else ((int32_t *)io)[tb] = (int32_t)tt;
        so32[tb] = ti;
        SCtx sx = { st, bbo, bio, bb, so, bto, nb, eos, ul, -1, po, pb, pl, iv, ul ? NULL : (int32_t *)io, sv, so32, 0, ul ? (int64_t *)io : NULL, NULL, 0, 0 };
        pthread_t th[64]; SArg sa[64];
        for (int32_t t = 0; t < w; t++) { sa[t].x = &sx; sa[t].tid = t; }
        if (nb > 0) {
            for (int32_t t = 1; t < w; t++) pthread_create(&th[t], NULL, scat_w, &sa[t]);
            scat_w(&sa[0]);
            for (int32_t t = 1; t < w; t++) pthread_join(th[t], NULL);
        }
        static const uint8_t eos_m[8] = {255, 255, 255, 255, 0, 0, 0, 0};
        memcpy(mm + (size_t)hl + bdb, eos_m, 8u);
        munmap(mm, total_file);
        close(fd);
        free(bb); free(bi); free(bt); free(po); free(pb); free(pl); free(bbo); free(bio); free(bto);
        return sx.er;
    }
    int32_t *iv = apath ? NULL : (int32_t *)acquire_slab_64(ivb + 64u), *sv = (int32_t *)acquire_slab_64(svb + 64u), *so32 = (int32_t *)acquire_slab_64(sob + 64u);
    void *io = acquire_slab_64(iob + 64u);
    uint8_t *rg = apath ? get_rings(w) : NULL;
    if ((apath && fd < 0) || (!apath && !iv) || !io || !sv || !so32 || (apath && !rg) ||
        (apath && ((posix_fallocate(fd, 0, (off_t)(hl + (int64_t)bdb + 8LL)) && ftruncate(fd, (off_t)(hl + (int64_t)bdb + 8LL))) || pw_all(fd, hdr, (size_t)hl, 0)))) {
        if (fd >= 0) close(fd);
        for (int32_t b = 0; b < nb; b++) { free(po[b]); free(pb[b]); free(pl[b]); }
        free(bb); free(bi); free(bt); free(po); free(pb); free(pl); free(bbo); free(bio); free(bto);
        release_slab_64(iv); release_slab_64(io); release_slab_64(sv); release_slab_64(so32);
        return -2;
    }
    if (ul) ((int64_t *)io)[tb] = tt; else ((int32_t *)io)[tb] = (int32_t)tt;
    so32[tb] = ti;
    SCtx sx = { st, bbo, bio, bb, so, bto, nb, eos, ul, fd, po, pb, pl, iv, ul ? NULL : (int32_t *)io, sv, so32, hl + (int64_t)ivo, ul ? (int64_t *)io : NULL, rg, 0, 0 };
    pthread_t th[64]; SArg sa[64];
    for (int32_t t = 0; t < w; t++) { sa[t].x = &sx; sa[t].tid = t; }
    if (nb > 0) {
        for (int32_t t = 1; t < w; t++) pthread_create(&th[t], NULL, scat_w, &sa[t]);
        scat_w(&sa[0]);
        for (int32_t t = 1; t < w; t++) pthread_join(th[t], NULL);
    }
    free(bb); free(bi); free(bt); free(po); free(pb); free(pl); free(bbo); free(bio); free(bto);
    if (apath) {
        static const uint8_t zp[8] = {0}, eos_m[8] = {255, 255, 255, 255, 0, 0, 0, 0};
        int e = sx.er;
        if (!e && ivo > iob) e = pw_all(fd, zp, ivo - iob, hl + (int64_t)iob);
        if (!e && soo > ivo + ivb) e = pw_all(fd, zp, soo - (ivo + ivb), hl + (int64_t)(ivo + ivb));
        if (!e && svo > soo + sob) e = pw_all(fd, zp, svo - (soo + sob), hl + (int64_t)(soo + sob));
        if (!e && bdb > svo + svb) e = pw_all(fd, zp, bdb - (svo + svb), hl + (int64_t)(svo + svb));
        if (!e) e = pw_all(fd, io, iob, hl);
        if (!e) e = pw_all(fd, so32, sob, hl + (int64_t)soo);
        if (!e) e = pw_all(fd, sv, svb, hl + (int64_t)svo);
        if (!e) e = pw_all(fd, eos_m, 8u, hl + (int64_t)bdb);
        close(fd);
        release_slab_64(io); release_slab_64(sv); release_slab_64(so32);
        return e;
    }
    obufs[0] = iv; obufs[1] = io; obufs[2] = sv; obufs[3] = so32;
    return sx.er;
}

/* ---------------- Parallel Parquet Snappy/Uncompressed Column Decoder ---------------- */
static inline uint32_t rd32_le(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static int snappy_decomp(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    size_t sp = 0; uint32_t ulen = 0, shift = 0;
    while (sp < src_len) {
        uint8_t b = src[sp++]; ulen |= (uint32_t)(b & 0x7fu) << shift;
        if (!(b & 0x80u)) break; shift += 7; if (shift >= 35) return -1;
    }
    if ((size_t)ulen > dst_cap) return -2;
    size_t dp = 0;
    while (sp < src_len) {
        uint8_t tag = src[sp++]; uint32_t kind = tag & 3u;
        if (kind == 0u) {
            uint32_t len = (tag >> 2) + 1u;
            if (len > 60u) {
                uint32_t nb = len - 60u; if (sp + nb > src_len) return -3;
                len = 1u; for (uint32_t i = 0; i < nb; i++) len += ((uint32_t)src[sp++]) << (8u * i);
            }
            if (sp + len > src_len || dp + len > (size_t)ulen) return -4;
            memcpy(dst + dp, src + sp, len); sp += len; dp += len;
        } else {
            uint32_t len, off;
            if (kind == 1u) { if (sp >= src_len) return -5; len = 4u + ((tag >> 2) & 7u); off = (((uint32_t)(tag >> 5)) << 8) | src[sp++]; }
            else if (kind == 2u) { if (sp + 2u > src_len) return -6; len = 1u + (tag >> 2); off = (uint32_t)src[sp] | ((uint32_t)src[sp + 1] << 8); sp += 2; }
            else { if (sp + 4u > src_len) return -7; len = 1u + (tag >> 2); off = rd32_le(src + sp); sp += 4; }
            if (off == 0u || off > dp || dp + len > (size_t)ulen) return -8;
            if (off >= len) { memcpy(dst + dp, dst + dp - off, len); dp += len; }
            else if (off >= 8u) { size_t end = dp + len; while (dp + 8u <= end) { memcpy(dst + dp, dst + dp - off, 8u); dp += 8u; } while (dp < end) { dst[dp] = dst[dp - off]; dp++; } }
            else { size_t end = dp + len; while (dp < end) { dst[dp] = dst[dp - off]; dp++; } }
        }
    }
    if (dp != (size_t)ulen) return -9;
    *out_len = dp; return 0;
}

typedef struct {
    const uint8_t *pay; int32_t comp_sz, uncomp_sz, ptype, num_vals, enc, def_enc;
    int32_t chunk_id, nullable, codec;
} PqPage;

typedef struct {
    const uint8_t **dict_ptrs; const int32_t *dict_lens; int32_t n_dict;
} PqDict;

static inline uint64_t t_varint(const uint8_t *b, size_t *p, size_t end) {
    uint64_t v = 0; int s = 0;
    while (*p < end) { uint8_t x = b[(*p)++]; v |= (uint64_t)(x & 0x7fu) << s; if (!(x & 0x80u)) return v; s += 7; }
    return 0;
}
static inline int64_t t_zz(uint64_t n) { return (int64_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u))); }
static int t_skip(const uint8_t *b, size_t *p, size_t end, uint8_t t) {
    switch (t) {
        case 1: case 2: return 0; case 3: *p += 1; return (*p <= end) ? 0 : -1;
        case 4: case 5: case 6: t_varint(b, p, end); return (*p <= end) ? 0 : -1;
        case 7: *p += 8; return (*p <= end) ? 0 : -1;
        case 8: { uint64_t n = t_varint(b, p, end); *p += (size_t)n; return (*p <= end) ? 0 : -1; }
        case 9: case 10: {
            if (*p >= end) return -1; uint8_t h = b[(*p)++]; uint32_t sz = (h >> 4) & 0xfu; uint8_t et = h & 0xfu;
            if (sz == 0xfu) sz = (uint32_t)t_varint(b, p, end);
            for (uint32_t i = 0; i < sz; i++) if (t_skip(b, p, end, et)) return -1; return 0;
        }
        case 11: {
            uint64_t sz = t_varint(b, p, end);
            if (sz) { if (*p >= end) return -1; uint8_t kv = b[(*p)++]; for (uint64_t i = 0; i < sz; i++) if (t_skip(b, p, end, (kv>>4)&0xfu)||t_skip(b, p, end, kv&0xfu)) return -1; }
            return 0;
        }
        case 12: { while (*p < end) { uint8_t x = b[(*p)++]; if (!x) return 0; if (!((x>>4)&0xfu)) t_varint(b, p, end); if (t_skip(b, p, end, x&0xfu)) return -1; } return -1; }
        default: return -1;
    }
}
static int parse_pq_page(const uint8_t *b, size_t *p, size_t end, PqPage *out) {
    memset(out, 0, sizeof(*out)); out->ptype = -1; out->enc = -1; int fid = 0;
    while (*p < end) {
        uint8_t x = b[(*p)++]; if (!x) { out->pay = b + *p; return 0; }
        int dt = (x >> 4) & 0xf; uint8_t t = x & 0xf;
        fid = dt ? (fid + dt) : (int)t_zz(t_varint(b, p, end));
        if (t == 5) { int32_t v = (int32_t)t_zz(t_varint(b, p, end)); if (fid == 1) out->ptype = v; else if (fid == 2) out->uncomp_sz = v; else if (fid == 3) out->comp_sz = v; }
        else if (t == 12 && (fid == 5 || fid == 7)) {
            int sfid = 0;
            while (*p < end) {
                uint8_t sx = b[(*p)++]; if (!sx) break; int sdt = (sx >> 4) & 0xf; uint8_t st = sx & 0xf;
                sfid = sdt ? (sfid + sdt) : (int)t_zz(t_varint(b, p, end));
                if (st == 5) { int32_t sv = (int32_t)t_zz(t_varint(b, p, end)); if (sfid == 1) out->num_vals = sv; else if (sfid == 2) out->enc = sv; else if (sfid == 3) out->def_enc = sv; }
                else if (t_skip(b, p, end, st)) return -1;
            }
        } else if (t_skip(b, p, end, t)) return -1;
    }
    return -1;
}
static int decode_rle_hyb(const uint8_t *src, size_t slen, int bw, int32_t nvals, uint32_t *dst) {
    if (bw == 0) { memset(dst, 0, (size_t)nvals * 4u); return 0; }
    size_t sp = 0; int32_t dp = 0; int byte_w = (bw + 7) >> 3; uint64_t mask = (bw == 32) ? 0xffffffffULL : ((1ULL << bw) - 1ULL);
    while (dp < nvals && sp < slen) {
        uint64_t hdr = 0; int sh = 0;
        while (sp < slen) { uint8_t b = src[sp++]; hdr |= (uint64_t)(b & 0x7fu) << sh; if (!(b & 0x80u)) break; sh += 7; }
        if (hdr & 1u) {
            int32_t cnt = (int32_t)(hdr >> 1) * 8, take = (dp + cnt <= nvals) ? cnt : (nvals - dp);
            size_t need = ((size_t)cnt * (size_t)bw + 7u) >> 3; if (sp + need > slen) return -1;
            uint64_t acc = 0; int abits = 0; size_t lp = sp;
            for (int32_t i = 0; i < take; i++) { while (abits < bw) { acc |= ((uint64_t)src[lp++]) << abits; abits += 8; } dst[dp++] = (uint32_t)(acc & mask); acc >>= bw; abits -= bw; }
            sp += need;
        } else {
            int32_t cnt = (int32_t)(hdr >> 1); if (sp + (size_t)byte_w > slen) return -2;
            uint32_t val = 0; for (int k = 0; k < byte_w; k++) val |= ((uint32_t)src[sp++]) << (8 * k);
            int32_t take = (dp + cnt <= nvals) ? cnt : (nvals - dp);
            for (int32_t i = 0; i < take; i++) dst[dp++] = val;
        }
    }
    return (dp == nvals) ? 0 : -3;
}

typedef struct {
    const PqDict *dicts; const PqPage *pages; int32_t n_pages, n_threads;
    uint8_t **w_buf; int64_t **w_off; int32_t *w_rows; int64_t *w_bytes;
    volatile int32_t err;
} PqDecCtx;
typedef struct { PqDecCtx *c; int32_t tid; } PqWArg;

static void *pq_range_w(void *va) {
    PqWArg *wa = (PqWArg *)va; PqDecCtx *c = wa->c; int32_t tid = wa->tid; free(va);
    int32_t p0 = (int32_t)((int64_t)tid * c->n_pages / c->n_threads);
    int32_t p1 = (int32_t)((int64_t)(tid + 1) * c->n_pages / c->n_threads);
    if (p0 >= p1) return NULL;
    size_t max_u = 4096u, ob_cap = 4096u; int32_t max_nv = 64, est_rows = 0;
    for (int32_t p = p0; p < p1; p++) {
        size_t u = (size_t)c->pages[p].uncomp_sz;
        if (u > max_u) max_u = u;
        if (c->pages[p].num_vals > max_nv) max_nv = c->pages[p].num_vals;
        ob_cap += (c->pages[p].enc == 0) ? u : ((size_t)c->pages[p].num_vals * 256u);
        est_rows += c->pages[p].num_vals;
    }
    uint8_t *ob = (uint8_t *)malloc(ob_cap + 64u);
    int64_t *oo = (int64_t *)malloc(((size_t)est_rows + 1u) * 8u);
    uint8_t *scratch = (uint8_t *)malloc(max_u + 4096u);
    uint32_t *lv = (uint32_t *)malloc((size_t)max_nv * 4u);
    uint32_t *dix = (uint32_t *)malloc((size_t)max_nv * 4u);
    if (!ob || !oo || !scratch || !lv || !dix) { free(ob); free(oo); free(scratch); free(lv); free(dix); __atomic_store_n(&c->err, -1, __ATOMIC_RELEASE); return NULL; }
    int64_t op = 0; int32_t r = 0; oo[0] = 0;
    for (int32_t p = p0; p < p1; p++) {
        if (__atomic_load_n(&c->err, __ATOMIC_RELAXED)) break;
        const PqPage *pg = &c->pages[p]; const uint8_t *raw; size_t ulen = (size_t)pg->uncomp_sz;
        if (pg->codec == 0) raw = pg->pay;
        else { size_t got = 0; if (snappy_decomp(pg->pay, (size_t)pg->comp_sz, scratch, max_u + 4096u, &got) != 0 || got != ulen) { __atomic_store_n(&c->err, -2, __ATOMIC_RELEASE); break; } raw = scratch; }
        size_t pos = 0; int32_t nv = pg->num_vals, n_valid = nv;
        if (pg->nullable) {
            if (pos + 4u > ulen) { __atomic_store_n(&c->err, -3, __ATOMIC_RELEASE); break; }
            uint32_t def_sz = rd32_le(raw + pos); pos += 4u;
            if (pos + def_sz > ulen || pg->def_enc != 3) { __atomic_store_n(&c->err, -4, __ATOMIC_RELEASE); break; }
            if (decode_rle_hyb(raw + pos, def_sz, 1, nv, lv) != 0) { __atomic_store_n(&c->err, -5, __ATOMIC_RELEASE); break; }
            pos += def_sz; n_valid = 0; for (int32_t i = 0; i < nv; i++) n_valid += (lv[i] == 1u);
        }
        if (pg->enc == 0) {
            if (op + (int64_t)ulen > (int64_t)ob_cap) {
                ob_cap = (size_t)op + ulen + (1u << 20);
                uint8_t *nb = (uint8_t *)realloc(ob, ob_cap); if (!nb) { __atomic_store_n(&c->err, -6, __ATOMIC_RELEASE); break; } ob = nb;
            }
            for (int32_t i = 0; i < nv; i++) {
                if (pg->nullable && lv[i] != 1u) continue;
                if (pos + 4u > ulen) { __atomic_store_n(&c->err, -7, __ATOMIC_RELEASE); break; }
                uint32_t sl = rd32_le(raw + pos); pos += 4u;
                if (pos + sl > ulen) { __atomic_store_n(&c->err, -8, __ATOMIC_RELEASE); break; }
                if (sl > 0u) { memcpy(ob + op, raw + pos, sl); op += (int64_t)sl; oo[++r] = op; }
                pos += sl;
            }
        } else if (pg->enc == 8 || pg->enc == 2) {
            if (pos >= ulen) { __atomic_store_n(&c->err, -9, __ATOMIC_RELEASE); break; }
            int bw = raw[pos++];
            if (decode_rle_hyb(raw + pos, ulen - pos, bw, n_valid, dix) != 0) { __atomic_store_n(&c->err, -10, __ATOMIC_RELEASE); break; }
            const PqDict *dk = &c->dicts[pg->chunk_id];
            int32_t vi = 0;
            for (int32_t i = 0; i < nv; i++) {
                if (pg->nullable && lv[i] != 1u) continue;
                uint32_t di = dix[vi++]; if (di >= (uint32_t)dk->n_dict) { __atomic_store_n(&c->err, -11, __ATOMIC_RELEASE); break; }
                int32_t sl = dk->dict_lens[di];
                if (sl > 0) {
                    if (op + sl > (int64_t)ob_cap) {
                        ob_cap = (ob_cap * 2u) + (size_t)sl + 1024u;
                        uint8_t *nb = (uint8_t *)realloc(ob, ob_cap); if (!nb) { __atomic_store_n(&c->err, -12, __ATOMIC_RELEASE); break; } ob = nb;
                    }
                    memcpy(ob + op, dk->dict_ptrs[di], (size_t)sl); op += sl; oo[++r] = op;
                }
            }
        } else { __atomic_store_n(&c->err, -13, __ATOMIC_RELEASE); break; }
    }
    free(scratch); free(lv); free(dix);
    c->w_buf[tid] = ob; c->w_off[tid] = oo; c->w_rows[tid] = r; c->w_bytes[tid] = op;
    return NULL;
}

typedef struct {
    void **mmaps; size_t *mlens; int32_t n_files;
    uint8_t **d_raws; const uint8_t ***d_ptrs; int32_t **d_lens; int32_t n_col_chunks;
    uint8_t **w_buf; int64_t **w_off; int32_t *w_rows; int64_t *w_bytes;
    int32_t n_threads; int64_t tot_rows; int64_t tot_bytes; int32_t err;
} PqMultiRes;

void free_pq_multi_c99(PqMultiRes *r) {
    if (!r) return;
    for (int32_t i = 0; i < r->n_threads; i++) { free(r->w_buf[i]); free(r->w_off[i]); }
    free(r->w_buf); free(r->w_off); free(r->w_rows); free(r->w_bytes);
    for (int32_t i = 0; i < r->n_col_chunks; i++) { free(r->d_raws[i]); free(r->d_ptrs[i]); free(r->d_lens[i]); }
    free(r->d_raws); free(r->d_ptrs); free(r->d_lens);
    for (int32_t i = 0; i < r->n_files; i++) if (r->mmaps[i]) munmap(r->mmaps[i], r->mlens[i]);
    free(r->mmaps); free(r->mlens); free(r);
}

PqMultiRes* decode_pq_multi_c99(
    const char **paths, int32_t n_files, const int32_t *c_fidx,
    const int64_t *c_off, const int64_t *c_comp, const int32_t *c_null, const int32_t *c_codec,
    int32_t n_chunks, int32_t req_threads
) {
    PqMultiRes *res = (PqMultiRes *)calloc(1u, sizeof(PqMultiRes));
    if (!res) return NULL;
    res->n_files = n_files; res->n_col_chunks = n_chunks;
    res->mmaps = (void **)calloc((size_t)n_files, sizeof(void *));
    res->mlens = (size_t *)calloc((size_t)n_files, sizeof(size_t));
    res->d_raws = (uint8_t **)calloc((size_t)n_chunks, sizeof(uint8_t *));
    res->d_ptrs = (const uint8_t ***)calloc((size_t)n_chunks, sizeof(uint8_t **));
    res->d_lens = (int32_t **)calloc((size_t)n_chunks, sizeof(int32_t *));
    for (int32_t i = 0; i < n_files; i++) {
        int fd = open(paths[i], O_RDONLY);
        if (fd < 0) { free_pq_multi_c99(res); return NULL; }
        struct stat st; if (fstat(fd, &st) < 0) { close(fd); free_pq_multi_c99(res); return NULL; }
        void *mm = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (mm == MAP_FAILED) { free_pq_multi_c99(res); return NULL; }
        madvise(mm, (size_t)st.st_size, MADV_WILLNEED);
        res->mmaps[i] = mm; res->mlens[i] = (size_t)st.st_size;
    }
    int32_t pcap = 256, np = 0;
    PqPage *pages = (PqPage *)malloc((size_t)pcap * sizeof(PqPage));
    PqDict *dicts = (PqDict *)calloc((size_t)n_chunks, sizeof(PqDict));
    for (int32_t ci = 0; ci < n_chunks; ci++) {
        int32_t fi = c_fidx[ci]; const uint8_t *b = (const uint8_t *)res->mmaps[fi];
        size_t pos = (size_t)c_off[ci], end = pos + (size_t)c_comp[ci];
        if (end > res->mlens[fi]) { free(pages); free(dicts); free_pq_multi_c99(res); return NULL; }
        int has_dict = 0; PqPage dpg; memset(&dpg, 0, sizeof(dpg));
        while (pos < end) {
            PqPage pg;
            if (parse_pq_page(b, &pos, end, &pg) != 0) { free(pages); free(dicts); free_pq_multi_c99(res); return NULL; }
            pos += (size_t)pg.comp_sz;
            if (pg.ptype == 2) { dpg = pg; has_dict = 1; }
            else if (pg.ptype == 0) {
                pg.chunk_id = ci; pg.nullable = c_null[ci]; pg.codec = c_codec[ci];
                if (np == pcap) { pcap *= 2; pages = (PqPage *)realloc(pages, (size_t)pcap * sizeof(PqPage)); }
                pages[np++] = pg;
            } else { free(pages); free(dicts); free_pq_multi_c99(res); return NULL; }
        }
        if (has_dict) {
            size_t dul = (size_t)dpg.uncomp_sz; uint8_t *dr = (uint8_t *)malloc(dul + 4u);
            if (c_codec[ci] == 0) memcpy(dr, dpg.pay, dul);
            else { size_t got = 0; if (snappy_decomp(dpg.pay, (size_t)dpg.comp_sz, dr, dul + 4u, &got) != 0 || got != dul) { free(dr); free(pages); free(dicts); free_pq_multi_c99(res); return NULL; } }
            int32_t nd = dpg.num_vals;
            const uint8_t **dp_p = (const uint8_t **)malloc((size_t)nd * sizeof(uint8_t *));
            int32_t *dl_p = (int32_t *)malloc((size_t)nd * sizeof(int32_t));
            size_t dp = 0;
            for (int32_t k = 0; k < nd; k++) { int32_t sl = (int32_t)rd32_le(dr + dp); dp += 4u; dp_p[k] = dr + dp; dl_p[k] = sl; dp += (size_t)sl; }
            res->d_raws[ci] = dr; res->d_ptrs[ci] = dp_p; res->d_lens[ci] = dl_p;
            dicts[ci].dict_ptrs = dp_p; dicts[ci].dict_lens = dl_p; dicts[ci].n_dict = nd;
        }
    }
    int32_t nt = np > 0 ? (req_threads < np ? req_threads : np) : 0;
    if (nt < 1) { free(pages); free(dicts); res->n_threads = 0; return res; }
    res->n_threads = nt;
    res->w_buf = (uint8_t **)calloc((size_t)nt, sizeof(uint8_t *));
    res->w_off = (int64_t **)calloc((size_t)nt, sizeof(int64_t *));
    res->w_rows = (int32_t *)calloc((size_t)nt, sizeof(int32_t));
    res->w_bytes = (int64_t *)calloc((size_t)nt, sizeof(int64_t));
    PqDecCtx ctx = { dicts, pages, np, nt, res->w_buf, res->w_off, res->w_rows, res->w_bytes, 0 };
    pthread_t *ths = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
    for (int32_t t = 0; t < nt; t++) { PqWArg *wa = (PqWArg *)malloc(sizeof(PqWArg)); wa->c = &ctx; wa->tid = t; pthread_create(&ths[t], NULL, pq_range_w, wa); }
    for (int32_t t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    free(ths); free(pages); free(dicts);
    res->err = ctx.err;
    if (!res->err) {
        int64_t tr = 0, tb = 0;
        for (int32_t t = 0; t < nt; t++) { tr += res->w_rows[t]; tb += res->w_bytes[t]; }
        res->tot_rows = tr; res->tot_bytes = tb;
    }
    return res;
}

typedef struct { PqMultiRes *r; int32_t tid; uint8_t *db; int64_t *doff; int64_t *bbase; int32_t *rbase; } PGArg;
static void *pgath_w(void *va) {
    PGArg *a = (PGArg *)va; PqMultiRes *r = a->r; int32_t t = a->tid;
    int64_t bo = a->bbase[t]; int32_t ro = a->rbase[t], nr = r->w_rows[t];
    const int64_t *so = r->w_off[t];
    if (r->w_bytes[t] > 0) memcpy(a->db + bo, r->w_buf[t], (size_t)r->w_bytes[t]);
    for (int32_t i = 1; i <= nr; i++) a->doff[ro + i] = bo + so[i];
    return NULL;
}

int32_t parallel_gather_pq_c99(PqMultiRes *r, uint8_t *dst_bytes, int64_t *dst_offs) {
    int32_t nt = r->n_threads; dst_offs[0] = 0;
    if (nt <= 0) return 0;
    int64_t bb[64]; int32_t rb[64]; int64_t bo = 0; int32_t ro = 0;
    for (int32_t i = 0; i < nt; i++) { bb[i] = bo; rb[i] = ro; bo += r->w_bytes[i]; ro += r->w_rows[i]; }
    pthread_t th[64]; PGArg args[64];
    for (int32_t i = 0; i < nt; i++) { args[i] = (PGArg){ r, i, dst_bytes, dst_offs, bb, rb }; }
    for (int32_t i = 1; i < nt; i++) pthread_create(&th[i], NULL, pgath_w, &args[i]);
    pgath_w(&args[0]);
    for (int32_t i = 1; i < nt; i++) pthread_join(th[i], NULL);
    return 0;
}
"""


class PqMultiRes(ctypes.Structure):
    """Mirror of C99 PqMultiRes result handle."""

    _fields_ = [
        ("mmaps", ctypes.c_void_p),
        ("mlens", ctypes.c_void_p),
        ("n_files", ctypes.c_int32),
        ("d_raws", ctypes.c_void_p),
        ("d_ptrs", ctypes.c_void_p),
        ("d_lens", ctypes.c_void_p),
        ("n_col_chunks", ctypes.c_int32),
        ("w_buf", ctypes.POINTER(ctypes.c_uint64)),
        ("w_off", ctypes.POINTER(ctypes.c_uint64)),
        ("w_rows", ctypes.POINTER(ctypes.c_int32)),
        ("w_bytes", ctypes.POINTER(ctypes.c_int64)),
        ("n_threads", ctypes.c_int32),
        ("tot_rows", ctypes.c_int64),
        ("tot_bytes", ctypes.c_int64),
        ("err", ctypes.c_int32),
    ]


def load_fused_c99_library() -> ctypes.CDLL | None:
    """Compile and cache the focused C99 Parquet + Radix-3 BFD shared library."""
    with _fused_lock:
        if "lib" in _fused_state:
            return _fused_state["lib"]
        cc = next((f for c in ("cc", "gcc", "clang") if (f := shutil.which(c))), None)
        if cc is None:
            return _fused_state.setdefault("lib", None)
        arch = os.uname().machine.lower()
        opt_flag = "-O2"
        digest = hashlib.sha256((_C99_FUSED_SRC + arch + cc + opt_flag).encode("utf-8")).hexdigest()[:16]
        cached_so = f"/tmp/halo_fused_c99_{digest}.so"
        if os.path.isfile(cached_so):
            lib = ctypes.CDLL(cached_so)
        else:
            fallbacks = (
                [["-mavx2", "-mpclmul"]]
                if arch in ("x86_64", "amd64")
                else ([["-march=armv8-a+crypto"]] if arch in ("aarch64", "arm64") else [])
            )
            with tempfile.TemporaryDirectory() as td:
                cp = f"{td}/fused.c"
                Path(cp).write_text(_C99_FUSED_SRC, encoding="utf-8")
                sp_tmp = f"/tmp/halo_fused_c99_{digest}.{os.getpid()}.so"
                proc = None
                for flg in (["-march=native"], *fallbacks, []):
                    proc = subprocess.run(
                        [cc, opt_flag, "-pipe", *flg, "-shared", "-fPIC", "-lpthread", "-x", "c", cp, "-o", sp_tmp],
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode == 0:
                        break
                if proc is None or proc.returncode != 0:
                    raise RuntimeError(f"C99 compiler {cc} failed: {proc.stderr.strip() if proc else ''}")
                os.replace(sp_tmp, cached_so)
                lib = ctypes.CDLL(cached_so)

        vp, i32, i64, sz = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_size_t
        cp_t, pi32, pi64, psz, pvp = (
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
        )
        specs = (
            ("acquire_slab_64", [sz], vp),
            ("release_slab_64", [vp], None),
            ("locate_vm_c99", [vp, sz, psz, psz, psz, psz], i32),
            ("minify_json_c99", [vp, sz, vp], sz),
            ("plan_bfd_c99", [vp, i32, i32, i32, i32, i32, i32, i32, pi32, pi64], vp),
            ("execute_bfd_scatter_c99", [vp, vp, vp, i32, i32, i32, cp_t, vp, i64, pvp], i32),
            (
                "decode_pq_multi_c99",
                [ctypes.POINTER(cp_t), i32, pi32, pi64, pi64, pi32, pi32, i32, i32],
                ctypes.POINTER(PqMultiRes),
            ),
            ("parallel_gather_pq_c99", [ctypes.POINTER(PqMultiRes), vp, vp], i32),
            ("free_pq_multi_c99", [ctypes.POINTER(PqMultiRes)], None),
        )
        for name, at, rt in specs:
            fn = getattr(lib, name)
            fn.argtypes = at
            fn.restype = rt
        return _fused_state.setdefault("lib", lib)


def build_packed_ipc_header_fast(large: bool, nb: int, nt: int, ni: int) -> bytes:
    """Construct the exact Arrow IPC Schema + RecordBatch stream header in O(1) without pyarrow IPC init."""
    buf = bytearray(_IPC_PREFIX_BYTES[large])
    iob = (nb + 1) * (8 if large else 4)
    ivo = (iob + 7) & ~7
    ivb = nt * 4
    soo = ivo + ((ivb + 7) & ~7)
    sob = (nb + 1) * 4
    svo = soo + ((sob + 7) & ~7)
    svb = ni * 4
    bdb = svo + ((svb + 7) & ~7)

    # RecordBatch FlatBuffer fields inside the 288-byte batch message starting at offset 536
    # Matches exact offsets produced by pyarrow.ipc.new_stream for schema(input_ids, seq_lengths).
    struct.pack_into("<q", buf, 576, bdb)
    struct.pack_into("<q", buf, 608, nb)
    # Buffers (offset, length): [0: null_ids, 1: off_ids, 2: null_vals, 3: vals, 4: null_len, 5: off_len, 6: null_lv, 7: lv]
    struct.pack_into("<qq", buf, 624, 0, 0)
    struct.pack_into("<qq", buf, 640, 0, iob)
    struct.pack_into("<qq", buf, 656, ivo, 0)
    struct.pack_into("<qq", buf, 672, ivo, ivb)
    struct.pack_into("<qq", buf, 688, soo, 0)
    struct.pack_into("<qq", buf, 704, soo, sob)
    struct.pack_into("<qq", buf, 720, svo, 0)
    struct.pack_into("<qq", buf, 736, svo, svb)
    # FieldNodes (length, null_count): [input_ids, input_ids.item, seq_lengths, seq_lengths.item]
    struct.pack_into("<qq", buf, 760, nb, 0)
    struct.pack_into("<qq", buf, 776, nt, 0)
    struct.pack_into("<qq", buf, 792, nb, 0)
    struct.pack_into("<qq", buf, 808, ni, 0)
    return bytes(buf)


def verify_gt_tokenizer_structure(
    raw_tj: bytes,
    tc: dict[str, Any],
    cfg: PreprocessingConfig,
    lib: ctypes.CDLL,
) -> tuple[bool, dict[str, int]]:
    """Verify in <1 ms via C99 skeleton scan that gigatoken matches HF BPE semantics bit-for-bit."""
    if (
        cfg.pad_token
        or cfg.eos_token
        or cfg.bos_token
        or cfg.chat_template
        or cfg.tokenizer_backend not in ("hf", "gigatoken")
    ):
        return (False, {})
    mv = np.frombuffer(raw_tj, dtype=np.uint8)
    v0, v1, m0, m1 = ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t()
    if (
        lib.locate_vm_c99(
            mv.ctypes.data_as(ctypes.c_void_p),
            len(mv),
            ctypes.byref(v0),
            ctypes.byref(v1),
            ctypes.byref(m0),
            ctypes.byref(m1),
        )
        != 0
    ):
        return (False, {})
    (a0, a1, ar), (b0, b1, br) = sorted(((int(v0.value), int(v1.value), b"{}"), (int(m0.value), int(m1.value), b"[]")))
    try:
        doc = json.loads((raw_tj[:a0] + ar + raw_tj[a1:b0] + br + raw_tj[b1:]).decode("utf-8"))
    except Exception:
        return (False, {})
    md, nm, pr = doc.get("model") or {}, doc.get("normalizer"), doc.get("pre_tokenizer")
    if (
        md.get("type") != "BPE"
        or md.get("dropout")
        or md.get("continuing_subword_prefix")
        or md.get("end_of_word_suffix")
        or (md.get("fuse_unk") and not md.get("byte_fallback"))
    ):
        return (False, {})
    sp_ok = (
        nm == {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        and (
            pr is None
            or (
                isinstance(pr, dict)
                and pr.get("type") == "Split"
                and pr.get("pattern") == {"String": " "}
                and not pr.get("invert", False)
            )
        )
    ) or (
        nm is None
        and isinstance(pr, dict)
        and pr.get("type") == "Metaspace"
        and pr.get("replacement", "▁") == "▁"
        and (pr.get("prepend_scheme") == "never" or pr.get("add_prefix_space") is False)
        and not pr.get("split", False)
    )
    bl_ok = bool(
        (nm is None or nm == {"type": "NFC"})
        and not md.get("byte_fallback")
        and md.get("unk_token") is None
        and isinstance(pr, dict)
        and (
            (pr.get("type") == "ByteLevel" and not pr.get("add_prefix_space", False) and pr.get("use_regex", True))
            or (
                pr.get("type") == "Sequence"
                and len(sts := (pr.get("pretokenizers") or [])) == 2
                and sts[0].get("type") == "Split"
                and sts[0].get("behavior") == "Isolated"
                and not sts[0].get("invert", False)
                and (sts[0].get("pattern") or {}).get("Regex", "") in _ALLOWED_PATS
                and sts[1].get("type") == "ByteLevel"
                and not sts[1].get("add_prefix_space", False)
                and not sts[1].get("use_regex", False)
            )
        )
    )
    if not (sp_ok or bl_ok):
        return (False, {})
    added_map: dict[str, int] = {}
    for x in doc.get("added_tokens") or ():
        if isinstance(x, dict) and isinstance(c := x.get("content"), str) and c and isinstance(x.get("id"), int):
            added_map[c] = int(x["id"])
    for k_str, info in (tc.get("added_tokens_decoder") or {}).items():
        if isinstance(info, dict) and isinstance(c := info.get("content"), str) and c:
            with contextlib.suppress(ValueError):
                added_map.setdefault(c, int(k_str))
    return (True, added_map)


def inspect_parquet_c99_plan(
    paths: list[str],
    field: str,
) -> tuple[bool, int, list[tuple[int, int, int, int, int]]]:
    """Check whether all Parquet shards can be decoded cleanly by C99 parallel Snappy/Uncompressed reader."""
    tot_rows = 0
    chunks: list[tuple[int, int, int, int, int]] = []
    for fidx, path in enumerate(paths):
        pf = pq.ParquetFile(path)
        sa = pf.schema_arrow
        if field not in sa.names:
            raise ValueError(f"Column {field!r} not found in {path}: {sa.names}")
        cidx = sa.get_field_index(field)
        ftype = sa.field(cidx).type
        if ftype not in (pa.string(), pa.large_string()):
            return (False, 0, [])
        pcol_schema = pf.schema.column(cidx)
        if pcol_schema.max_repetition_level != 0 or pcol_schema.max_definition_level not in (0, 1):
            return (False, 0, [])
        nullable = int(pcol_schema.max_definition_level == 1)
        tot_rows += pf.metadata.num_rows
        for rg_i in range(pf.metadata.num_row_groups):
            col = pf.metadata.row_group(rg_i).column(cidx)
            if col.compression == "UNCOMPRESSED":
                codec = 0
            elif col.compression == "SNAPPY":
                codec = 1
            else:
                return (False, 0, [])
            encs = {str(e) for e in col.encodings}
            if not encs <= {"PLAIN", "RLE", "RLE_DICTIONARY", "PLAIN_DICTIONARY"}:
                return (False, 0, [])
            start_off = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
            chunks.append((fidx, int(start_off), int(col.total_compressed_size), nullable, codec))
    return (True, tot_rows, chunks)


def _decode_pq_to_awkward_str(
    paths: list[str],
    chunks: list[tuple[int, int, int, int, int]],
    threads: int,
    lib: ctypes.CDLL,
) -> tuple[Any, np.ndarray, np.ndarray] | None:
    if _AK is None or not chunks:
        return None
    n_files, n_chunks = len(paths), len(chunks)
    c_paths = (ctypes.c_char_p * n_files)(*(p.encode("utf-8") for p in paths))
    c_fidx = (ctypes.c_int32 * n_chunks)(*(c[0] for c in chunks))
    c_off = (ctypes.c_int64 * n_chunks)(*(c[1] for c in chunks))
    c_comp = (ctypes.c_int64 * n_chunks)(*(c[2] for c in chunks))
    c_null = (ctypes.c_int32 * n_chunks)(*(c[3] for c in chunks))
    c_codec = (ctypes.c_int32 * n_chunks)(*(c[4] for c in chunks))
    res_p = lib.decode_pq_multi_c99(c_paths, n_files, c_fidx, c_off, c_comp, c_null, c_codec, n_chunks, threads)
    if not res_p:
        return None
    try:
        res = res_p.contents
        if res.err != 0 or res.tot_rows <= 0:
            return None
        buf = np.empty(res.tot_bytes, dtype=np.uint8)
        offs = np.empty(res.tot_rows + 1, dtype=np.int64)
        lib.parallel_gather_pq_c99(res_p, ctypes.c_void_p(buf.ctypes.data), ctypes.c_void_p(offs.ctypes.data))
        ak_str = _AK.Array(
            _AK.contents.ListOffsetArray(
                _AK.index.Index64(offs),
                _AK.contents.NumpyArray(buf, parameters={"__array__": "char"}),
                parameters={"__array__": "string"},
            )
        )
        return (ak_str, buf, offs)
    finally:
        lib.free_pq_multi_c99(res_p)


_prefetch_lock = threading.Lock()
_prefetch_slot: dict[str, Any] = {}


def _try_load_cached_c99_fast() -> ctypes.CDLL | None:
    """Return cached C99 library immediately if already loaded or compiled on disk (never blocks on gcc)."""
    if (lib := _fused_state.get("lib")) is not None:
        return lib
    cc = next((f for c in ("cc", "gcc", "clang") if (f := shutil.which(c))), None)
    if cc is None:
        return None
    arch = os.uname().machine.lower()
    digest = hashlib.sha256((_C99_FUSED_SRC + arch + cc + "-O2").encode("utf-8")).hexdigest()[:16]
    if os.path.isfile(f"/tmp/halo_fused_c99_{digest}.so"):
        return load_fused_c99_library()
    return None


def _load_gt_minified(raw_tj: bytes) -> Any:
    """Minify pretty-printed tokenizer.json in C99 (~5 ms) and parse directly via gigatoken_rs.load_hf_json."""
    if _GT is None:
        return None
    payload: bytes = raw_tj
    lib = _try_load_cached_c99_fast()
    if lib is not None and len(raw_tj) > 4096:
        src_np = np.frombuffer(raw_tj, dtype=np.uint8)
        dst_np = np.empty(len(raw_tj), dtype=np.uint8)
        out_len = int(
            lib.minify_json_c99(
                ctypes.c_void_p(src_np.ctypes.data),
                len(raw_tj),
                ctypes.c_void_p(dst_np.ctypes.data),
            )
        )
        if 0 < out_len < len(raw_tj):
            payload = dst_np[:out_len].tobytes()
    rs = getattr(_GT, "gigatoken_rs", None)
    if rs is not None and hasattr(rs, "load_hf_json"):
        return rs.load_hf_json(payload)
    return _GT.Tokenizer.from_json(payload)


def prefetch_gt_tokenizer_async(tj_path: str) -> None:
    """Kick off background C99 JSON minification + gigatoken_rs.load_hf_json at entry to run_dataset_preparation."""
    if _GT is None or _AK is None or not tj_path or not os.path.isfile(tj_path):
        return
    box: dict[str, Any] = {"path": tj_path, "raw": None, "gt": None, "done": threading.Event()}

    def _run() -> None:
        try:
            raw = Path(tj_path).read_bytes()
            box["raw"] = raw
            box["gt"] = _load_gt_minified(raw)
        except Exception:
            box["gt"] = None
        finally:
            box["done"].set()

    th = threading.Thread(target=_run, daemon=True)
    with _prefetch_lock:
        _prefetch_slot.clear()
        _prefetch_slot["box"] = box
    th.start()


def _pop_prefetched_gt(tj_path: str | None) -> dict[str, Any] | None:
    if not tj_path:
        return None
    with _prefetch_lock:
        box = _prefetch_slot.pop("box", None)
    if box is not None and box.get("path") == tj_path:
        return box
    return None


def try_fused_c99_parquet_bake(
    paths: list[str],
    raw_tj: bytes | None,
    tc: dict[str, Any] | None,
    es: str | None,
    config: PreprocessingConfig,
    th: int,
    apath: str,
    tj_path: str | None = None,
) -> tuple[bool, int, int, int, int, bool]:
    """Run overlapped minified GT load + C99 Parquet decode -> zero-copy Awkward BPE -> C99 Radix-3 BFD mmap Arrow IPC.

    Returns ``(ok, tot_rows, nbins, vsz, eid, large_list)``.
    """
    has_tj = bool(raw_tj is not None or (tj_path and os.path.isfile(tj_path)))
    if _GT is None or _AK is None or not has_tj or tc is None or config.max_length > 131072:
        return (False, 0, 0, 0, 0, False)

    prefetched = _pop_prefetched_gt(tj_path)
    # Leave physical core headroom so C99 Parquet decode finishes behind f_gt without hyperthread contention.
    pq_th = max(1, th // 2) if th >= 8 else max(1, th - 1) if th > 2 else th
    with env_pinned("RAYON_NUM_THREADS", str(th)):
        with ThreadPoolExecutor(max_workers=3) as pool:
            if prefetched is not None:
                f_gt = None
            elif raw_tj is not None:
                f_gt = pool.submit(_load_gt_minified, raw_tj)
            else:
                def _read_and_load(p: str) -> tuple[bytes, Any]:
                    b = Path(p).read_bytes()
                    return b, _load_gt_minified(b)
                f_gt = pool.submit(_read_and_load, tj_path)
            f_lib = pool.submit(load_fused_c99_library)
            pq_ok, tot_rows, chunks = inspect_parquet_c99_plan(paths, config.text_field)
            if not pq_ok or tot_rows == 0 or not chunks:
                return (False, 0, 0, 0, 0, False)
            if raw_tj is None:
                raw_tj = prefetched.get("raw") if prefetched is not None else None
            if raw_tj is None and tj_path:
                raw_tj = Path(tj_path).read_bytes()
            lib = f_lib.result()
            if lib is None or raw_tj is None:
                return (False, 0, 0, 0, 0, False)
            struct_ok, added_map = verify_gt_tokenizer_structure(raw_tj, tc, config, lib)
            if not struct_ok:
                return (False, 0, 0, 0, 0, False)
            eid0: int | None = added_map.get(es) if isinstance(es, str) else None
            if isinstance(es, str) and eid0 is None:
                return (False, 0, 0, 0, 0, False)

            logger.info("[fast_arrow_bfd tier] fused_c99_parquet_v4 model=%s", config.model_name_or_path)
            decoded = _decode_pq_to_awkward_str(paths, chunks, pq_th, lib)
            try:
                if prefetched is not None:
                    prefetched["done"].wait()
                    gt = prefetched["gt"]
                else:
                    gt_res = f_gt.result() if f_gt is not None else None
                    gt = gt_res[1] if isinstance(gt_res, tuple) else gt_res
            except Exception:
                gt = None

        if gt is None or decoded is None:
            return (False, 0, 0, 0, 0, False)

        ak_str, _buf, _offs = decoded
        vsz = max(
            int(gt.vocab_size),
            max((int(k) + 1 for k in (tc.get("added_tokens_decoder") or {})), default=0),
        )
        ae = bool(config.append_eos and eid0 is not None)
        eid = int(eid0 or 0)

        # Tokenize all rows directly from zero-copy Awkward buffer across Rayon pool.
        ak_out = gt.encode_batch(ak_str, parallel=(th > 1))

    # Overlap freeing ~400 MB decoded text buffers with C99 BFD plan + mmap scatter.
    drop_box: list[Any] = [ak_str, _buf, _offs, decoded]
    del ak_str, _buf, _offs, decoded

    def _drop_bufs(box: list[Any]) -> None:
        box.clear()

    drop_th = threading.Thread(target=_drop_bufs, args=(drop_box,), daemon=True)
    drop_th.start()

    lay = ak_out.layout
    if hasattr(lay, "offsets") and hasattr(lay, "content"):
        o_raw = np.asarray(lay.offsets.data)
        t_raw = np.asarray(lay.content.data)
        if (
            o_raw.dtype == np.int64
            and o_raw.flags.c_contiguous
            and t_raw.dtype in (np.uint32, np.int32)
            and t_raw.flags.c_contiguous
        ):
            o_np = o_raw
            t_np = t_raw.view(np.int32)
        else:
            o_np = np.ascontiguousarray(o_raw, dtype=np.int64)
            t_np = np.ascontiguousarray(t_raw, dtype=np.int32)
    else:
        arr = _AK.to_arrow(ak_out, extensionarray=False).combine_chunks()
        o_np = np.ascontiguousarray(arr.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
        t_np = np.ascontiguousarray(arr.values.to_numpy(zero_copy_only=False), dtype=np.int32)

    nv = len(o_np) - 1
    if nv <= 0 or len(t_np) == 0:
        drop_th.join()
        return (False, tot_rows, 0, vsz, eid, False)

    st4 = (ctypes.c_int32 * 4)()
    ott = ctypes.c_int64(0)
    ob = (ctypes.c_void_p * 4)()
    h = lib.plan_bfd_c99(
        ctypes.c_void_p(o_np.ctypes.data),
        nv,
        config.max_length,
        1000,
        int(ae),
        1,
        th,
        0,
        st4,
        ctypes.byref(ott),
    )
    if not h:
        drop_th.join()
        raise RuntimeError("C99 Radix-3 BFD planning failed")
    lg, nb, nt, ni = bool(st4[3]), int(st4[1]), int(ott.value), int(st4[2])
    hdr = build_packed_ipc_header_fast(lg, nb, nt, ni) if int(st4[0]) else b""
    rc = lib.execute_bfd_scatter_c99(
        ctypes.c_void_p(h),
        ctypes.c_void_p(t_np.ctypes.data),
        ctypes.c_void_p(o_np.ctypes.data),
        eid,
        th,
        0,
        apath.encode("utf-8") if hdr else None,
        hdr or None,
        len(hdr) if hdr else -1,
        ob,
    )
    if rc != 0:
        drop_th.join()
        raise RuntimeError(f"C99 Radix-3 BFD scatter failed: rc={rc}")
    # Release ~360 MB token output buffers asynchronously so munmap does not stall artifact publish.
    out_box: list[Any] = [ak_out, o_np, t_np]
    del ak_out, o_np, t_np
    threading.Thread(target=_drop_bufs, args=(out_box,), daemon=True).start()
    return (True, tot_rows, nb if hdr else 0, vsz, eid, lg)
