# SPDX-License-Identifier: LicenseRef-Halo-License
"""Raw-text BPE tokenization via 8 KB seam-closure algebra and 16.6 KB L1d Radix-64 BFD Arrow IPC packing."""

from __future__ import annotations

import bisect
import contextlib
import ctypes
import glob
import hashlib
import importlib.util
import itertools
import json
import logging
import os
import shutil
import struct
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.sources.paths import METADATA_FILE
from halo.env import env_pinned

logger, PACK_BATCH_ROWS, _PAGE_DOCS, _BAD_IMG, _c99_lock, _GT, _AK = logging.getLogger(__name__), 1000, 8000, frozenset({"image", "images"}), threading.Lock(), (importlib.import_module("gigatoken") if importlib.util.find_spec("gigatoken") else None), (importlib.import_module("awkward") if importlib.util.find_spec("awkward") else None)
_O200K_P, _TEKKEN_P, _QWEN_P = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_PAT_MODE, _UNPACKED_SCH, _c99_state = {_O200K_P: 2, _TEKKEN_P: 3, _QWEN_P: 4, r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": 5, r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+": 6}, (pa.schema([pa.field("input_ids", pa.list_(pa.int32())), pa.field("attention_mask", pa.list_(pa.int8()))]), pa.schema([pa.field("input_ids", pa.large_list(pa.int32())), pa.field("attention_mask", pa.large_list(pa.int8()))])), {}

_C99_SRC = r"""
#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef MADV_POPULATE_READ
#define H_PREF(a, n) (void)madvise((void *)(a), (n), MADV_POPULATE_READ)
#elif defined(POSIX_MADV_WILLNEED)
#define H_PREF(a, n) (void)posix_madvise((void *)(a), (n), POSIX_MADV_WILLNEED)
#else
#define H_PREF(a, n) ((void)(a), (void)(n))
#endif
#ifdef POSIX_FADV_WILLNEED
#define H_FADV(fd) (void)posix_fadvise((fd), 0, 0, POSIX_FADV_WILLNEED)
#else
#define H_FADV(fd) ((void)(fd))
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#if defined(__AVX512F__)
#define H_AVX512_COMPACT(src, n, dst, i, j, sw) do { if (!(sw)) { __m512i z = _mm512_setzero_si512(); for (; (i) + 16 <= (n); (i) += 16) { __m512i v = _mm512_loadu_si512((const void *)((src) + (i))); __mmask16 m = _mm512_cmpneq_epi32_mask(v, z); _mm512_mask_compressstoreu_epi32((dst) + (j), m, v); (j) += __builtin_popcount((unsigned)m); } } } while (0)
#else
#define H_AVX512_COMPACT(src, n, dst, i, j, sw) ((void)(sw))
#endif
#if defined(__AVX2__) && defined(__PCLMUL__)
static inline int32_t compact_i32(const int32_t *src, int32_t n, int32_t *dst, int32_t sw) { int32_t i = 0, j = 0; H_AVX512_COMPACT(src, n, dst, i, j, sw); for (; i < n; i++) { int32_t v = src[i]; dst[j] = v; j += (v != 0); } return j; } static inline void cp_nt(int32_t *d, const int32_t *s, size_t n, int32_t sw, int32_t big) { if (!sw && big && !(((uintptr_t)d) & 31u) && n >= 8u) { size_t i = 0; for (; i + 8u <= n; i += 8u) _mm256_stream_si256((__m256i *)(d + i), _mm256_loadu_si256((const __m256i *)(s + i))); for (; i < n; i++) d[i] = s[i]; return; } memcpy(d, s, n * 4u); } static inline void nt_fence(int32_t sw, int32_t big) { if (!sw && big) _mm_sfence(); } static inline uint64_t pxor64(uint64_t q, int32_t sw) { if (!sw) return (uint64_t)_mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128((long long)q), _mm_set1_epi8(-1), 0)); q ^= q << 1; q ^= q << 2; q ^= q << 4; q ^= q << 8; q ^= q << 16; q ^= q << 32; return q; } static inline size_t swar256_vec(const uint8_t *buf, size_t n, int32_t sw, const uint8_t *lo, const uint8_t *hi, uint64_t *ac, uint32_t *ct, uint64_t *h8) { size_t i = 0; if (!sw && n >= 32u) { __m256i vlo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lo)), vhi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)hi)), mf = _mm256_set1_epi8(15); uint8_t t[32]; for (; i + 32u <= n; i += 32u) { __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i)); _mm256_storeu_si256((__m256i *)t, _mm256_or_si256(_mm256_and_si256(_mm256_shuffle_epi8(vlo, _mm256_and_si256(v, mf)), _mm256_shuffle_epi8(vhi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mf))), _mm256_and_si256(v, _mm256_set1_epi8(-128)))); for (int k = 0; k < 32; k++) *ac += 1ULL << ((t[k] ? __builtin_ctz((unsigned)t[k]) : 3) << 3); if ((*ct += 32u) >= 224u) { for (int g = 0; g < 8; g++) h8[g] += (*ac >> (g << 3)) & 255ULL; *ac = 0ULL; *ct = 0u; } } } return i; } static inline int simd_sp_vec(const uint8_t *s, uint8_t *d, size_t n, int32_t sw, size_t *io) { size_t i = 0; if (!sw && n >= 32u) { __m256i v1 = _mm256_set1_epi8(1), v20 = _mm256_set1_epi8(32); for (; i + 32u <= n; i += 32u) { __m256i v = _mm256_loadu_si256((const __m256i *)(s + i)); if (_mm256_movemask_epi8(v) || _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v1))) return 0; _mm256_storeu_si256((__m256i *)(d + i), _mm256_blendv_epi8(v, v1, _mm256_cmpeq_epi8(v, v20))); } } *io = i; return 1; } static inline int simd_asc_vec(const uint8_t *s, size_t n, int32_t sw, size_t *io) { size_t i = 0; if (!sw && n >= 32u) for (; i + 32u <= n; i += 32u) if (_mm256_movemask_epi8(_mm256_loadu_si256((const __m256i *)(s + i)))) return 0; *io = i; return 1; }
#else
#define H_SWAR_FALLBACK 1
#endif
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_CRYPTO)
#define H_PMULL64(q, sw) do { if (!(sw)) return (uint64_t)vmull_p64((poly64_t)(q), (poly64_t)~0ULL); } while (0)
#else
#define H_PMULL64(q, sw) ((void)(sw))
#endif
static uint8_t g_clut[256][16]; static volatile int g_clut_rd = 0; static void init_clut(void) { if (__atomic_load_n(&g_clut_rd, __ATOMIC_ACQUIRE) == 2) return; int ex = 0; if (__atomic_compare_exchange_n(&g_clut_rd, &ex, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) { for (int m = 0; m < 256; m++) { int w = 0; for (int b = 0; b < 4; b++) if ((m >> b) & 1) for (int c = 0; c < 4; c++) g_clut[m][w++] = (uint8_t)(b * 4 + c); while (w < 16) g_clut[m][w++] = 255u; } __atomic_store_n(&g_clut_rd, 2, __ATOMIC_RELEASE); } else while (__atomic_load_n(&g_clut_rd, __ATOMIC_ACQUIRE) != 2) {} } static inline int32_t compact_i32(const int32_t *src, int32_t n, int32_t *dst, int32_t sw) { int32_t i = 0, j = 0; if (!sw && n >= 4) { init_clut(); static const uint32_t wb[4] = {1u, 2u, 4u, 8u}; uint32x4_t vw = vld1q_u32(wb); for (; i + 4 <= n; i += 4) { uint32x4_t v = vld1q_u32((const uint32_t *)(src + i)); uint32_t m = vaddvq_u32(vandq_u32(vtstq_u32(v, v), vw)); vst1q_u8((uint8_t *)(dst + j), vqtbl1q_u8(vreinterpretq_u8_u32(v), vld1q_u8(g_clut[m]))); j += __builtin_popcount(m); } } for (; i < n; i++) { int32_t v = src[i]; dst[j] = v; j += (v != 0); } return j; } static inline void cp_nt(int32_t *d, const int32_t *s, size_t n, int32_t sw, int32_t big) { (void)sw; (void)big; memcpy(d, s, n * 4u); } static inline void nt_fence(int32_t sw, int32_t big) { (void)sw; (void)big; } static inline uint64_t pxor64(uint64_t q, int32_t sw) { H_PMULL64(q, sw); q ^= q << 1; q ^= q << 2; q ^= q << 4; q ^= q << 8; q ^= q << 16; q ^= q << 32; return q; } static inline size_t swar256_vec(const uint8_t *buf, size_t n, int32_t sw, const uint8_t *lo, const uint8_t *hi, uint64_t *ac, uint32_t *ct, uint64_t *h8) { size_t i = 0; if (!sw && n >= 16u) { uint8x16_t vlo = vld1q_u8(lo), vhi = vld1q_u8(hi), mf = vdupq_n_u8(15), m8 = vdupq_n_u8(128); uint8_t t[16]; for (; i + 16u <= n; i += 16u) { uint8x16_t v = vld1q_u8(buf + i); vst1q_u8(t, vorrq_u8(vandq_u8(vqtbl1q_u8(vlo, vandq_u8(v, mf)), vqtbl1q_u8(vhi, vshrq_n_u8(v, 4))), vandq_u8(v, m8))); for (int k = 0; k < 16; k++) *ac += 1ULL << ((t[k] ? __builtin_ctz((unsigned)t[k]) : 3) << 3); if ((*ct += 16u) >= 240u) { for (int g = 0; g < 8; g++) h8[g] += (*ac >> (g << 3)) & 255ULL; *ac = 0ULL; *ct = 0u; } } } return i; } static inline int simd_sp_vec(const uint8_t *s, uint8_t *d, size_t n, int32_t sw, size_t *io) { size_t i = 0; if (!sw && n >= 16u) { uint8x16_t v1 = vdupq_n_u8(1), v20 = vdupq_n_u8(32), v80 = vdupq_n_u8(128); for (; i + 16u <= n; i += 16u) { uint8x16_t v = vld1q_u8(s + i); if (vmaxvq_u8(vorrq_u8(vandq_u8(v, v80), vceqq_u8(v, v1)))) return 0; vst1q_u8(d + i, vbslq_u8(vceqq_u8(v, v20), v1, v)); } } *io = i; return 1; } static inline int simd_asc_vec(const uint8_t *s, size_t n, int32_t sw, size_t *io) { size_t i = 0; if (!sw && n >= 16u) { uint8x16_t m = vdupq_n_u8(128); for (; i + 16u <= n; i += 16u) if (vmaxvq_u8(vandq_u8(vld1q_u8(s + i), m))) return 0; } *io = i; return 1; }
#else
#define H_SWAR_FALLBACK 1
#endif
#ifdef H_SWAR_FALLBACK
static inline int32_t compact_i32(const int32_t *src, int32_t n, int32_t *dst, int32_t sw) { (void)sw; int32_t j = 0; for (int32_t i = 0; i < n; i++) { int32_t v = src[i]; dst[j] = v; j += (v != 0); } return j; } static inline void cp_nt(int32_t *d, const int32_t *s, size_t n, int32_t sw, int32_t big) { (void)sw; (void)big; memcpy(d, s, n * 4u); } static inline void nt_fence(int32_t sw, int32_t big) { (void)sw; (void)big; } static inline uint64_t pxor64(uint64_t q, int32_t sw) { (void)sw; q ^= q << 1; q ^= q << 2; q ^= q << 4; q ^= q << 8; q ^= q << 16; q ^= q << 32; return q; } static inline size_t swar256_vec(const uint8_t *b, size_t n, int32_t s, const uint8_t *l, const uint8_t *h, uint64_t *a, uint32_t *c, uint64_t *o) { (void)b; (void)n; (void)s; (void)l; (void)h; (void)a; (void)c; (void)o; return 0; } static inline int simd_sp_vec(const uint8_t *s, uint8_t *d, size_t n, int32_t sw, size_t *io) { (void)s; (void)d; (void)n; (void)sw; *io = 0; return 1; } static inline int simd_asc_vec(const uint8_t *s, size_t n, int32_t sw, size_t *io) { (void)s; (void)n; (void)sw; *io = 0; return 1; }
#endif
static inline void prefault_ro(const void *p, size_t n) { if (p && n >= 65536u) { uintptr_t a = (uintptr_t)p & ~4095ULL; H_PREF(a, n + ((uintptr_t)p - a)); } } void fadvise_c99(const char *p) { int fd = open(p, O_RDONLY); if (fd >= 0) { H_FADV(fd); close(fd); } } enum { RING_B = 2u << 20, RING_S = (2u << 20) + 4352u, PAD64 = 64u }; static volatile char g_lk = 0; static uint8_t *g_rg = NULL; static size_t g_rc = 0; void *acquire_slab_64(size_t s) { void *p = NULL; size_t al = s >= 8192u ? 32768u : 64u, sz = s < 64u ? 64u : ((s + 63u) & ~63ULL); return posix_memalign(&p, al, sz) ? NULL : p; } void release_slab_64(void *p) { free(p); } void *ones_i8_c99(size_t n) { void *p = acquire_slab_64((n > 0 ? n : 1u) + 64u); if (p && n > 0) memset(p, 1, n); return p; } static uint8_t *get_rings(int32_t nt) { size_t nd = (size_t)nt * RING_S; while (__atomic_test_and_set(&g_lk, __ATOMIC_ACQUIRE)) {} if (g_rc < nd) { void *p = NULL; if (!posix_memalign(&p, 32768u, nd) && p) { free(g_rg); g_rg = (uint8_t *)p; g_rc = nd; } } uint8_t *r = g_rc >= nd ? g_rg : NULL; __atomic_clear(&g_lk, __ATOMIC_RELEASE); return r; } static int pw_all(int fd, const void *b, size_t n, int64_t o) { for (const uint8_t *p = (const uint8_t *)b; n > 0;) { ssize_t w = pwrite(fd, p, n, (off_t)o); if (w < 0) { if (errno == EINTR) continue; return -1; } p += w; o += w; n -= (size_t)w; } return 0; } typedef struct { uint64_t l0, l1[32], l2[2048]; } Radix3; static inline void r3_set(Radix3 *t, int32_t cap) { uint32_t c = (uint32_t)(cap - 1); t->l2[c >> 6] |= 1ULL << (c & 63u); t->l1[c >> 12] |= 1ULL << ((c >> 6) & 63u); t->l0 |= 1ULL << (c >> 12); } static inline void r3_clr(Radix3 *t, int32_t cap) { uint32_t c = (uint32_t)(cap - 1), i2 = c >> 6, i1 = c >> 12; if (!(t->l2[i2] &= ~(1ULL << (c & 63u))) && !(t->l1[i1] &= ~(1ULL << (i2 & 63u)))) t->l0 &= ~(1ULL << i1); } static inline int32_t r3_fnd(const Radix3 *t, int32_t need, int32_t sl) { if (need >= sl) return sl; uint32_t c = (uint32_t)(need - 1), i2 = c >> 6, i1 = c >> 12, nb = (i2 & 63u) + 1u; uint64_t m2 = t->l2[i2] & (~0ULL << (c & 63u)), m1 = nb < 64u ? (t->l1[i1] & (~0ULL << nb)) : 0ULL, m0; if (m2) return (int32_t)((i2 << 6) + (uint32_t)__builtin_ctzll(m2) + 1u); if (m1) { uint32_t h = (i1 << 6) + (uint32_t)__builtin_ctzll(m1); return (int32_t)((h << 6) + (uint32_t)__builtin_ctzll(t->l2[h]) + 1u); } if (!(m0 = (i1 + 1u < 32u) ? (t->l0 & (~0ULL << (i1 + 1u))) : 0ULL)) return sl; uint32_t h1 = (uint32_t)__builtin_ctzll(m0), h2 = (h1 << 6) + (uint32_t)__builtin_ctzll(t->l1[h1]); return (int32_t)((h2 << 6) + (uint32_t)__builtin_ctzll(t->l2[h2]) + 1u); } typedef struct { const int64_t *so; const int32_t *vi; int32_t nv, br, sl, ae, nb, *bb, *bi, **po, **pb, **pl; int64_t *bt; volatile int32_t nx, er; } PCtx; static void *plan_w(void *arg) { PCtx *x = (PCtx *)arg; int32_t sl = x->sl, br = x->br, b2 = br + 2; size_t hb = (((size_t)(sl > br ? sl : br) + 4u) * 4u + 63u) & ~63ULL, rb = (sizeof(Radix3) + 63u) & ~63ULL; uint8_t *ws = (uint8_t *)acquire_slab_64(rb + hb * 3u + 4u * PAD64 + (size_t)b2 * 20u + 256u); if (!ws) { __atomic_store_n(&x->er, -1, __ATOMIC_RELEASE); return NULL; } Radix3 *rt = (Radix3 *)ws; int32_t *hd = (int32_t *)(ws + rb + PAD64), *tl = (int32_t *)((uint8_t *)hd + hb + PAD64), *ct = (int32_t *)((uint8_t *)tl + hb + PAD64), *ln = (int32_t *)((uint8_t *)ct + hb + PAD64), *si = ln + b2, *nx = si + b2, *ib = nx + b2, *dg = ib + b2; memset(rt, 0, sizeof(Radix3)); memset(hd, 0xFF, ((size_t)sl + 1u) * 4u); while (!__atomic_load_n(&x->er, __ATOMIC_RELAXED)) { int32_t b = __atomic_fetch_add(&x->nx, 1, __ATOMIC_RELAXED); if (b >= x->nb) break; int32_t d0 = b * br, n = x->nv - d0 > br ? br : x->nv - d0, mx = 0, nb = 0, ac = 0; int64_t nt = 0; for (int32_t i = 0; i < n; i++) { int32_t id = x->vi[d0 + i] - 1; int64_t rl = x->so[id + 1] - x->so[id], el = rl + (rl < sl ? x->ae : 0); int32_t cl = (int32_t)(el > sl ? sl : el); ln[i] = cl; if (cl > mx) mx = cl; } memset(ct, 0, ((size_t)mx + 2u) * 4u); for (int32_t i = 0; i < n; i++) ct[ln[i]]++; for (int32_t l = mx; l >= 1; l--) { int32_t c = ct[l]; ct[l] = ac; ac += c; } for (int32_t i = 0; i < n; i++) si[ct[ln[i]]++] = i; memset(dg, 0, ((size_t)n + 1u) * 4u); for (int32_t s = 0; s < n; s++) { int32_t oi = si[s], dl = ln[oi], sp = r3_fnd(rt, dl, sl), id = sp < sl ? hd[sp] : nb++; if (sp < sl && (hd[sp] = nx[id]) < 0) r3_clr(rt, sp); ib[s] = id; dg[id]++; nt += dl; if (sp - dl > 0) { int32_t rm = sp - dl; nx[id] = -1; if (hd[rm] < 0) { hd[rm] = tl[rm] = id; r3_set(rt, rm); } else { nx[tl[rm]] = id; tl[rm] = id; } } } for (uint64_t m0 = rt->l0; m0; m0 &= m0 - 1ULL) { uint32_t i1 = (uint32_t)__builtin_ctzll(m0); uint64_t m1 = rt->l1[i1]; rt->l1[i1] = 0ULL; for (; m1; m1 &= m1 - 1ULL) { uint32_t i2 = (i1 << 6) + (uint32_t)__builtin_ctzll(m1); uint64_t m2 = rt->l2[i2]; rt->l2[i2] = 0ULL; for (; m2; m2 &= m2 - 1ULL) hd[(i2 << 6) + (uint32_t)__builtin_ctzll(m2) + 1u] = -1; } } rt->l0 = 0ULL; int32_t *bs = (int32_t *)malloc(((size_t)nb + 1u) * 4u), *od = (int32_t *)malloc((size_t)n * 4u), *ol = (int32_t *)malloc((size_t)n * 4u); if (!bs || !od || !ol) { free(bs); free(od); free(ol); __atomic_store_n(&x->er, -2, __ATOMIC_RELEASE); break; } bs[0] = 0; for (int32_t k = 0; k < nb; k++) { ct[k] = bs[k]; bs[k + 1] = bs[k] + dg[k]; } for (int32_t s = 0; s < n; s++) { int32_t oi = si[s], p = ct[ib[s]]++; od[p] = x->vi[d0 + oi] - 1; ol[p] = ln[oi]; } x->bb[b] = nb; x->bt[b] = nt; x->bi[b] = n; x->po[b] = od; x->pb[b] = bs; x->pl[b] = ol; } release_slab_64(ws); return NULL; } typedef struct { const int32_t *st, *bbo, *bio, *bb; const int64_t *so, *bto; int32_t nb, eos, ul, fd, sw, big, **po, **pb, **pl, *iv, *io32, *sv, *so32; int64_t fo, *io64; uint8_t *rg; volatile int32_t nx, er; } SCtx; typedef struct { SCtx *x; int32_t tid; } SArg; static void *scat_w(void *va) { SArg *a = (SArg *)va; SCtx *x = a->x; int32_t *rg = x->rg ? (int32_t *)(x->rg + (size_t)a->tid * RING_S) : NULL; size_t rc = RING_B >> 2; while (!__atomic_load_n(&x->er, __ATOMIC_RELAXED)) { int32_t b = __atomic_fetch_add(&x->nx, 1, __ATOMIC_RELAXED); if (b >= x->nb) break; int32_t nb = x->bb[b]; if (!nb) continue; int32_t bb = x->bbo[b], ib = x->bio[b]; int64_t tc = x->bto[b], fc = tc; size_t ru = 0; for (int32_t k = 0; k < nb; k++) { int32_t gb = bb + k, i0 = x->pb[b][k], i1 = x->pb[b][k + 1]; if (x->ul) x->io64[gb] = tc; else x->io32[gb] = (int32_t)tc; x->so32[gb] = ib + i0; for (int32_t m = i0; m < i1; m++) { int32_t id = x->po[b][m], l = x->pl[b][m]; x->sv[ib + m] = l; int64_t s0 = x->so[id], rl = x->so[id + 1] - s0; int32_t cp = rl < l ? (int32_t)rl : l, pe = cp < l; const int32_t *sp = x->st + s0; if (x->fd >= 0) { for (int32_t rm = cp, of = 0; rm > 0;) { if (ru == rc && (pw_all(x->fd, rg, ru * 4u, x->fo + fc * 4LL) ? (__atomic_store_n(&x->er, -9, __ATOMIC_RELEASE), 1) : (fc += (int64_t)ru, ru = 0, 0))) break; int32_t tk = (size_t)rm <= rc - ru ? rm : (int32_t)(rc - ru); memcpy(rg + ru, sp + of, (size_t)tk * 4u); ru += (size_t)tk; of += tk; rm -= tk; } if (pe) { if (ru == rc) { if (pw_all(x->fd, rg, ru * 4u, x->fo + fc * 4LL)) __atomic_store_n(&x->er, -9, __ATOMIC_RELEASE); fc += (int64_t)ru; ru = 0; } rg[ru++] = x->eos; } } else { if (cp > 0) cp_nt(x->iv + tc, sp, (size_t)cp, x->sw, x->big); if (pe) x->iv[tc + cp] = x->eos; } tc += l; } } if (x->fd >= 0 && ru > 0 && !__atomic_load_n(&x->er, __ATOMIC_RELAXED) && pw_all(x->fd, rg, ru * 4u, x->fo + fc * 4LL)) __atomic_store_n(&x->er, -9, __ATOMIC_RELEASE); free(x->po[b]); free(x->pb[b]); free(x->pl[b]); } if (x->fd < 0) nt_fence(x->sw, x->big); return NULL; } typedef struct { int32_t nv, tb, ti, ul; int64_t tt; void *iv, *io, *sv, *so; } BfdH; void *plan_bfd_c99(const int64_t *so, int32_t nd, int32_t sl, int32_t br, int32_t ae, int32_t de, int32_t nt, int32_t sw, int32_t *st4, int64_t *ott) { if (sl < 1 || sl > 131072) return NULL; int32_t *raw = (int32_t *)acquire_slab_64(((size_t)nd + 16u) * 4u), *vi = (int32_t *)acquire_slab_64(((size_t)nd + 16u) * 4u); if (!raw || !vi) { release_slab_64(raw); release_slab_64(vi); return NULL; } for (int32_t i = 0; i < nd; i++) { int64_t rl = so[i + 1] - so[i]; raw[i] = (!(de && !rl) && rl + ae > 0) ? (i + 1) : 0; } int32_t nv = compact_i32(raw, nd, vi, sw); release_slab_64(raw); BfdH *h = (BfdH *)calloc(1u, sizeof(BfdH)); if (!h) { release_slab_64(vi); return NULL; } h->nv = nv; int32_t nb = nv > 0 ? (nv + br - 1) / br : 0, *bb = (int32_t *)calloc((size_t)nb + 1u, 4u), *bi = (int32_t *)calloc((size_t)nb + 1u, 4u), w = nt < 1 ? 1 : (nt > 64 ? 64 : (nt > nb && nb > 0 ? nb : nt)); int64_t *bt = (int64_t *)calloc((size_t)nb + 1u, 8u); int32_t **po = (int32_t **)calloc((size_t)nb + 1u, 8u), **pb = (int32_t **)calloc((size_t)nb + 1u, 8u), **pl = (int32_t **)calloc((size_t)nb + 1u, 8u); PCtx px = {so, vi, nv, br, sl, ae, nb, bb, bi, po, pb, pl, bt, 0, 0}; pthread_t th[64]; if (nb > 0) { for (int32_t t = 1; t < w; t++) pthread_create(&th[t], NULL, plan_w, &px); plan_w(&px); for (int32_t t = 1; t < w; t++) pthread_join(th[t], NULL); } if (px.er) { for (int32_t b = 0; b < nb; b++) { free(po[b]); free(pb[b]); free(pl[b]); } free(bb); free(bi); free(bt); free(po); free(pb); free(pl); release_slab_64(vi); free(h); return NULL; } for (int32_t b = 0; b < nb; b++) { h->tb += bb[b]; h->tt += bt[b]; h->ti += bi[b]; } h->ul = h->tt >= 2147483647LL; h->iv = bb; h->io = bt; h->sv = bi; void **m = (void **)malloc(32u); m[0] = po; m[1] = pb; m[2] = pl; m[3] = (void *)(intptr_t)nb; h->so = m; release_slab_64(vi); st4[0] = h->nv; st4[1] = h->tb; st4[2] = h->ti; st4[3] = h->ul; *ott = h->tt; return h; } int32_t execute_bfd_scatter_c99(void *vh, const int32_t *st, const int64_t *so, int32_t eos, int32_t nt, int32_t sw, const char *apath, const void *hdr, int64_t hl, void **obufs) { BfdH *h = (BfdH *)vh; int32_t *bb = (int32_t *)h->iv, *bi = (int32_t *)h->sv, ul = h->ul, nv_h = h->nv; int64_t *bt = (int64_t *)h->io; void **m = (void **)h->so; int32_t **po = (int32_t **)m[0], **pb = (int32_t **)m[1], **pl = (int32_t **)m[2], nb = (int32_t)(intptr_t)m[3]; free(m); free(h); if (hl < 0) { for (int32_t b = 0; b < nb; b++) { free(po[b]); free(pb[b]); free(pl[b]); } free(bb); free(bi); free(bt); free(po); free(pb); free(pl); return 0; } if (st && so && nv_h > 0) prefault_ro(st, (size_t)so[nv_h] * 4u); int fd = apath ? open(apath, O_CREAT | O_TRUNC | O_RDWR, 0666) : -1; int32_t *bbo = (int32_t *)malloc(((size_t)nb + 1u) * 4u), *bio = (int32_t *)malloc(((size_t)nb + 1u) * 4u), tb = 0, ti = 0; int64_t *bto = (int64_t *)malloc(((size_t)nb + 1u) * 8u), tt = 0; for (int32_t b = 0; b < nb; b++) { bbo[b] = tb; bto[b] = tt; bio[b] = ti; tb += bb[b]; tt += bt[b]; ti += bi[b]; } size_t iob = ((size_t)tb + 1u) * (ul ? 8u : 4u), ivo = (iob + 7u) & ~7u, ivb = (size_t)tt * 4u, soo = ivo + ((ivb + 7u) & ~7u), sob = ((size_t)tb + 1u) * 4u, svo = soo + ((sob + 7u) & ~7u), svb = (size_t)ti * 4u, bdb = svo + ((svb + 7u) & ~7u); int32_t *iv = apath ? NULL : (int32_t *)acquire_slab_64(ivb + 64u), *sv = (int32_t *)acquire_slab_64(svb + 64u), *so32 = (int32_t *)acquire_slab_64(sob + 64u), w = nt < 1 ? 1 : (nt > 64 ? 64 : (nt > nb && nb > 0 ? nb : nt)); void *io = acquire_slab_64(iob + 64u); uint8_t *rg = apath ? get_rings(w) : NULL; if ((apath && fd < 0) || (!apath && !iv) || !io || !sv || !so32 || (apath && !rg) || (apath && ((posix_fallocate(fd, 0, (off_t)(hl + (int64_t)bdb + 8LL)) && ftruncate(fd, (off_t)(hl + (int64_t)bdb + 8LL))) || pw_all(fd, hdr, (size_t)hl, 0)))) { if (fd >= 0) close(fd); for (int32_t b = 0; b < nb; b++) { free(po[b]); free(pb[b]); free(pl[b]); } free(bb); free(bi); free(bt); free(po); free(pb); free(pl); free(bbo); free(bio); free(bto); release_slab_64(iv); release_slab_64(io); release_slab_64(sv); release_slab_64(so32); return -2; } if (ul) ((int64_t *)io)[tb] = tt; else ((int32_t *)io)[tb] = (int32_t)tt; so32[tb] = ti; SCtx sx = {st, bbo, bio, bb, so, bto, nb, eos, ul, fd, sw, ivb > (8u << 20), po, pb, pl, iv, ul ? NULL : (int32_t *)io, sv, so32, hl + (int64_t)ivo, ul ? (int64_t *)io : NULL, rg, 0, 0}; pthread_t th[64]; SArg sa[64]; for (int32_t t = 0; t < w; t++) { sa[t].x = &sx; sa[t].tid = t; } if (nb > 0) { for (int32_t t = 1; t < w; t++) pthread_create(&th[t], NULL, scat_w, &sa[t]); scat_w(&sa[0]); for (int32_t t = 1; t < w; t++) pthread_join(th[t], NULL); } free(bb); free(bi); free(bt); free(po); free(pb); free(pl); free(bbo); free(bio); free(bto); if (apath) { static const uint8_t zp[8] = {0}, eos_m[8] = {255, 255, 255, 255, 0, 0, 0, 0}; int e = sx.er; if (!e && ivo > iob) e = pw_all(fd, zp, ivo - iob, hl + (int64_t)iob); if (!e && soo > ivo + ivb) e = pw_all(fd, zp, soo - (ivo + ivb), hl + (int64_t)(ivo + ivb)); if (!e && svo > soo + sob) e = pw_all(fd, zp, svo - (soo + sob), hl + (int64_t)(soo + sob)); if (!e && bdb > svo + svb) e = pw_all(fd, zp, bdb - (svo + svb), hl + (int64_t)(svo + svb)); if (!e) e = pw_all(fd, io, iob, hl); if (!e) e = pw_all(fd, so32, sob, hl + (int64_t)soo); if (!e) e = pw_all(fd, sv, svb, hl + (int64_t)svo); if (!e) e = pw_all(fd, eos_m, 8u, hl + (int64_t)bdb); close(fd); release_slab_64(io); release_slab_64(sv); release_slab_64(so32); return e; } obufs[0] = iv; obufs[1] = io; obufs[2] = sv; obufs[3] = so32; return sx.er; } static void swar256_hist(const uint8_t *buf, size_t n, int32_t sw, uint64_t h8[8]) { static const uint8_t lo[16] = {21,1,25,1,1,1,1,1,1,5,9,1,33,5,1,1}, hi[16] = {12,0,22,2,1,33,1,1,128,128,128,128,128,128,128,128}; uint64_t ac = 0ULL; uint32_t ct = 0u; size_t i = swar256_vec(buf, n, sw, lo, hi, &ac, &ct, h8); for (; i < n; i++) { uint8_t m = (lo[buf[i] & 15u] & hi[buf[i] >> 4]) | (buf[i] & 128u); ac += 1ULL << ((m ? __builtin_ctz((unsigned)m) : 3) << 3); if (++ct == 250u) { for (int g = 0; g < 8; g++) h8[g] += (ac >> (g << 3)) & 255ULL; ac = 0ULL; ct = 0u; } } if (ac) for (int g = 0; g < 8; g++) h8[g] += (ac >> (g << 3)) & 255ULL; } int32_t scan_jsonl_c99(const uint8_t *buf, size_t n, const char *key, size_t kl, int32_t sw, int32_t *orw, void **ob, void **oo, void **ofl, uint64_t *h8) { prefault_ro(buf, n); memset(h8, 0, 64u); swar256_hist(buf, n, sw, h8); size_t cap = (n / 32u) + 64u, dp = 0, ls = 0; int32_t rw = 0; int64_t *of = (int64_t *)malloc((cap + 1u) * 8u); uint8_t *fl = (uint8_t *)malloc(cap + 1u), *ds = (uint8_t *)acquire_slab_64(n + 64u); if (!of || !fl || !ds) { free(of); free(fl); release_slab_64(ds); return -1; } of[0] = 0; const uint64_t EV = 0x5555555555555555ULL, OD = 0xAAAAAAAAAAAAAAAAULL; while (ls < n) { size_t le = ls; while (le < n && buf[le] != '\n') le++; size_t rl = le - ls; while (rl > 0 && (buf[ls + rl - 1u] == '\r' || buf[ls + rl - 1u] == ' ' || buf[ls + rl - 1u] == '\t')) rl--; size_t p0 = ls; while (p0 < ls + rl && (buf[p0] == ' ' || buf[p0] == '\t')) p0++; if (p0 < ls + rl) { if ((size_t)rw + 2u >= cap) { cap *= 2u; of = (int64_t *)realloc(of, (cap + 1u) * 8u); fl = (uint8_t *)realloc(fl, cap + 1u); } const uint8_t *lp = buf + p0; size_t ln = (ls + rl) - p0, ss = 0, vs = 0, ve = 0; uint64_t po = 0ULL, iq = 0ULL; int dpth = 0, st = 0, fn = 0, py = 0, hb = 0, cb = 0; for (size_t b = 0; b < ln && !py && fn != 2; b += 64u) { size_t lm = ln - b < 64u ? ln - b : 64u; uint64_t bs = 0ULL, qt = 0ULL, es; for (size_t i = 0; i < lm; i++) { if (lp[b + i] == '\\') bs |= 1ULL << i; else if (lp[b + i] == '"') qt |= 1ULL << i; } if (!bs) { es = po; po = 0ULL; } else { uint64_t pt = bs & ~po, sr = pt & ~(pt << 1); unsigned long long ec = 0, oc = 0; (void)__builtin_uaddll_overflow(pt, sr & EV, &ec); int co = __builtin_uaddll_overflow(pt, sr & OD, &oc); es = (((uint64_t)ec & ~pt) & OD) | (((uint64_t)oc & ~pt) & EV) | po; po = (uint64_t)co; } uint64_t uq = qt & ~es, in = pxor64(uq, sw) ^ iq; iq = (uint64_t)(-(int64_t)(in >> 63)); for (size_t i = 0; i < lm; i++) { size_t ix = b + i; uint8_t c = lp[ix]; int u = (int)((uq >> i) & 1ULL), q = (int)((in >> i) & 1ULL); if (u) { if (q) { ss = ix + 1u; cb = 0; } else if (dpth == 1 && st == 0) st = (!cb && ix - ss == kl && !memcmp(lp + ss, key, kl)) ? 1 : 0; else if (dpth == 1 && st == 2) { vs = ss; ve = ix; hb = cb; fn = 2; break; } } else if (q) { if (c == '\\') cb = 1; } else if (c == '{' || c == '[') { if (++dpth == 2 && st == 2) { py = 1; break; } st = 0; } else if (c == '}' || c == ']') { dpth--; st = 0; } else if (c == ':' && dpth == 1 && st == 1) st = 2; else if (c == ',' && dpth == 1) st = 0; else if (st == 2 && dpth == 1 && c != ' ' && c != '\t') { if (c == 'n' && ix + 4u <= ln && !memcmp(lp + ix, "null", 4u)) { vs = ve = 0; hb = 0; fn = 2; break; } py = 1; break; } } } if (!py && fn == 2) { if (!hb) { if (ve > vs) { memcpy(ds + dp, lp + vs, ve - vs); dp += ve - vs; } fl[rw] = 0; } else { size_t sv = dp; for (size_t k = vs; k < ve; k++) { if (lp[k] != '\\') { ds[dp++] = lp[k]; continue; } if (++k >= ve) { py = 1; break; } uint8_t e = lp[k]; if (e == '"' || e == '\\' || e == '/') ds[dp++] = e; else if (e == 'n') ds[dp++] = '\n'; else if (e == 'r') ds[dp++] = '\r'; else if (e == 't') ds[dp++] = '\t'; else if (e == 'b') ds[dp++] = '\b'; else if (e == 'f') ds[dp++] = '\f'; else { py = 1; break; } } if (py) dp = sv; else fl[rw] = 0; } } else py = 1; if (py) { memcpy(ds + dp, lp, ln); dp += ln; fl[rw] = 1; } of[++rw] = (int64_t)dp; } ls = le + 1u; } void *fo = acquire_slab_64(((size_t)rw + 1u) * 8u), *ff = acquire_slab_64((size_t)rw + 64u); memcpy(fo, of, ((size_t)rw + 1u) * 8u); if (rw > 0) memcpy(ff, fl, (size_t)rw); free(of); free(fl); *orw = rw; *ob = ds; *oo = fo; *ofl = ff; return 0; } static size_t fnd_box(const uint8_t *r, size_t n, size_t s, const char *k, size_t kl, uint8_t op, uint8_t cl, size_t *o0) { for (size_t p = s; p + kl < n;) { const uint8_t *hit = (const uint8_t *)memchr(r + p, '"', n - p); if (!hit) return 0; p = (size_t)(hit - r); if (p + kl >= n || memcmp(r + p, k, kl)) { p++; continue; } p += kl; while (p < n && (r[p] == ' ' || r[p] == '\t' || r[p] == '\r' || r[p] == '\n')) p++; if (p >= n || r[p] != ':') continue; p++; while (p < n && (r[p] == ' ' || r[p] == '\t' || r[p] == '\r' || r[p] == '\n')) p++; if (p >= n || r[p] != op) continue; *o0 = p; int d = 1, q = 0; for (p++; p < n; p++) { uint8_t c = r[p]; if (q) { if (c == '\\') p++; else if (c == '"') q = 0; } else if (c == '"') q = 1; else if (c == op) d++; else if (c == cl && !--d) return p + 1u; } return 0; } return 0; } int32_t locate_vm_c99(const uint8_t *r, size_t n, size_t *v0, size_t *v1, size_t *m0, size_t *m1) { size_t ms = 0; for (size_t p = 0; p + 7 < n;) { const uint8_t *h = (const uint8_t *)memchr(r + p, '"', n - p); if (!h) break; p = (size_t)(h - r); if (p + 7 < n && !memcmp(r + p, "\"model\"", 7)) { ms = p + 7; break; } p++; } *v1 = fnd_box(r, n, ms, "\"vocab\"", 7, '{', '}', v0); *m1 = fnd_box(r, n, ms, "\"merges\"", 8, '[', ']', m0); return (*v1 && *m1) ? 0 : -1; } typedef struct { uint32_t hl, o; int32_t id; } VSlot; typedef struct { uint64_t k, rv; } MSlot; typedef struct { uint64_t adj[256][4], add2[256][4], add2e[256][4], add3[64], add1[4]; int32_t base_id[256], byte_fb[256], mode, bf, ign, n_add, *add_off; uint32_t vm, mm; uint8_t *va, *add_buf; VSlot *vt; MSlot *mt; } BpeEng; static inline int hx1(uint8_t c) { return c >= 48 && c <= 57 ? c - 48 : (c >= 97 && c <= 102 ? c - 87 : (c >= 65 && c <= 70 ? c - 55 : -1)); } static size_t jstr(const uint8_t *r, size_t p, size_t lim, uint8_t *out, size_t cap, size_t *nx) { size_t k = 0; while (p < lim && r[p] != '"') { uint8_t c = r[p++]; if (c == '\\' && p < lim) { uint8_t e = r[p++]; if (e == '"' || e == '\\' || e == '/') c = e; else if (e == 'n') c = 10; else if (e == 'r') c = 13; else if (e == 't') c = 9; else if (e == 'b') c = 8; else if (e == 'f') c = 12; else if (e == 'u' && p + 4 <= lim) { uint32_t u = (uint32_t)((hx1(r[p]) << 12) | (hx1(r[p + 1]) << 8) | (hx1(r[p + 2]) << 4) | hx1(r[p + 3])); p += 4; if (u >= 0xD800u && u <= 0xDBFFu && p + 6 <= lim && r[p] == '\\' && r[p + 1] == 'u') { uint32_t l = (uint32_t)((hx1(r[p + 2]) << 12) | (hx1(r[p + 3]) << 8) | (hx1(r[p + 4]) << 4) | hx1(r[p + 5])); if (l >= 0xDC00u && l <= 0xDFFFu) { u = 0x10000u + ((u - 0xD800u) << 10) + (l - 0xDC00u); p += 6; } } if (k + 4 >= cap) return (size_t)-1; if (u < 0x80u) out[k++] = (uint8_t)u; else if (u < 0x800u) { out[k++] = (uint8_t)(0xC0u | (u >> 6)); out[k++] = (uint8_t)(0x80u | (u & 63u)); } else if (u < 0x10000u) { out[k++] = (uint8_t)(0xE0u | (u >> 12)); out[k++] = (uint8_t)(0x80u | ((u >> 6) & 63u)); out[k++] = (uint8_t)(0x80u | (u & 63u)); } else { out[k++] = (uint8_t)(0xF0u | (u >> 18)); out[k++] = (uint8_t)(0x80u | ((u >> 12) & 63u)); out[k++] = (uint8_t)(0x80u | ((u >> 6) & 63u)); out[k++] = (uint8_t)(0x80u | (u & 63u)); } continue; } } if (k + 1 >= cap) return (size_t)-1; out[k++] = c; } *nx = p < lim ? p + 1u : p; return k; } static int32_t to_surr(const uint8_t *s, size_t n, int32_t mode, const int16_t *u2b, uint8_t *d, int32_t *hb) { *hb = -1; size_t k = 0; if (mode == 1) { if (n == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') { int a = hx1(s[3]), b = hx1(s[4]); if (a >= 0 && b >= 0) *hb = (a << 4) | b; } for (size_t i = 0; i < n; i++) { if (s[i] == 1u) return -1; if (i + 2 < n && s[i] == 0xE2u && s[i + 1] == 0x96u && s[i + 2] == 0x81u) { d[k++] = 1u; i += 2; } else d[k++] = s[i]; } return (int32_t)k; } for (size_t i = 0; i < n; i++) { uint32_t cp = s[i]; if (cp >= 0x80u) { if ((cp & 0xE0u) != 0xC0u || i + 1 >= n) return -1; cp = ((cp & 0x1Fu) << 6) | (s[++i] & 0x3Fu); } if (cp >= 512u || u2b[cp] < 0) return -1; d[k++] = (uint8_t)u2b[cp]; } return (int32_t)k; } static inline uint64_t h_fnv2(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) { uint64_t h = 14695981039346656037ULL; for (size_t i = 0; i < na; i++) h = (h ^ a[i]) * 1099511628211ULL; for (size_t i = 0; i < nb; i++) h = (h ^ b[i]) * 1099511628211ULL; h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; return (h ^ (h >> 33)) | 1ULL; } static inline int32_t v_get2(const BpeEng *e, const uint8_t *a, size_t na, const uint8_t *b, size_t nb) { uint32_t tot = (uint32_t)(na + nb); if (tot >= 4095u) return -1; uint64_t h = h_fnv2(a, na, b, nb); uint32_t tag = ((uint32_t)(h >> 32) & 0xFFFFE000u) | 0x1000u | tot; for (uint32_t i = (uint32_t)h & e->vm;; i = (i + 1u) & e->vm) { uint32_t sh = e->vt[i].hl; if (!sh) return -1; if (sh == tag && !memcmp(e->va + e->vt[i].o, a, na) && (!nb || !memcmp(e->va + e->vt[i].o + na, b, nb))) return e->vt[i].id; } } static inline uint32_t m_get(const BpeEng *e, int32_t u, int32_t v, int32_t *oid) { uint64_t k = (((uint64_t)(uint32_t)u + 1ULL) << 32) | (uint32_t)v, h = k * 0x9E3779B97F4A7C15ULL; for (uint32_t i = (uint32_t)(h >> 32) & e->mm;; i = (i + 1u) & e->mm) { uint64_t sk = e->mt[i].k; if (!sk) return UINT32_MAX; if (sk == k) { uint64_t rv = e->mt[i].rv; *oid = (int32_t)(uint32_t)rv; return (uint32_t)(rv >> 32); } } } void free_bpe_c99(void *ve) { if (!ve) return; BpeEng *e = (BpeEng *)ve; free(e->va); free(e->vt); free(e->mt); free(e->add_buf); free(e->add_off); release_slab_64(e); } typedef struct { BpeEng *e; const uint8_t *r; size_t m0, m1; const uint32_t *mp; uint32_t nm; const int16_t *u2b; volatile uint32_t nx; } MBCtx; static void *mb_w(void *va) { MBCtx *x = (MBCtx *)va; BpeEng *e = x->e; uint64_t la[256][4]; memset(la, 0, sizeof(la)); uint8_t tb[16384], ub[8192], vb[8192]; for (;;) { uint32_t b0 = __atomic_fetch_add(&x->nx, 4096u, __ATOMIC_RELAXED); if (b0 >= x->nm) break; for (uint32_t cr = b0, b1 = b0 + 4096u < x->nm ? b0 + 4096u : x->nm; cr < b1; cr++) { size_t p = x->m0 + x->mp[cr], nx = 0, u_rl = 0, v_rl = 0; uint8_t *u_rp = tb, *v_rp = tb + 8192; if (x->r[p] == '[') { while (p < x->m1 && x->r[p] != '"') p++; u_rl = jstr(x->r, p + 1u, x->m1, u_rp, 8192u, &nx); p = nx; while (p < x->m1 && x->r[p] != '"') p++; v_rl = jstr(x->r, p + 1u, x->m1, v_rp, 8192u, &nx); } else { size_t wl = jstr(x->r, p + 1u, x->m1, tb, sizeof(tb), &nx), sp = 0; while (sp < wl && tb[sp] != ' ') sp++; u_rl = sp; v_rp = tb + sp + 1u; v_rl = sp < wl ? wl - sp - 1u : 0; } if (u_rl == (size_t)-1 || v_rl == (size_t)-1) continue; int32_t hu = -1, hv = -1, sul = to_surr(u_rp, u_rl, e->mode, x->u2b, ub, &hu), svl = to_surr(v_rp, v_rl, e->mode, x->u2b, vb, &hv); if (sul <= 0 || svl <= 0) continue; uint8_t c1 = hu >= 0 ? (uint8_t)hu : ub[sul - 1], c2 = hv >= 0 ? (uint8_t)hv : vb[0]; la[c1][c2 >> 6] |= 1ULL << (c2 & 63u); la[ub[sul - 1]][vb[0] >> 6] |= 1ULL << (vb[0] & 63u); if (sul + svl >= 4095) continue; int32_t iu = v_get2(e, ub, (size_t)sul, NULL, 0), iv = v_get2(e, vb, (size_t)svl, NULL, 0), iuv = v_get2(e, ub, (size_t)sul, vb, (size_t)svl); if (iu >= 0 && iv >= 0 && iuv >= 0) { uint64_t k = (((uint64_t)(uint32_t)iu + 1ULL) << 32) | (uint32_t)iv, rv = ((uint64_t)cr << 32) | (uint32_t)iuv, h = k * 0x9E3779B97F4A7C15ULL; for (uint32_t i = (uint32_t)(h >> 32) & e->mm;; i = (i + 1u) & e->mm) { uint64_t sk = __atomic_load_n(&e->mt[i].k, __ATOMIC_ACQUIRE); if (!sk) (void)__atomic_compare_exchange_n(&e->mt[i].k, &sk, k, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE); if (!sk || sk == k) { uint64_t cv = __atomic_load_n(&e->mt[i].rv, __ATOMIC_ACQUIRE); while (rv < cv && !__atomic_compare_exchange_n(&e->mt[i].rv, &cv, rv, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {} break; } } } } } for (int a = 0; a < 256; a++) for (int b = 0; b < 4; b++) if (la[a][b]) __atomic_fetch_or(&e->adj[a][b], la[a][b], __ATOMIC_RELAXED); return NULL; } void *build_bpe_c99(const uint8_t *r, size_t v0, size_t v1, size_t m0, size_t m1, int32_t mode, int32_t bf, int32_t ign, const uint8_t *ab, const int32_t *ao, int32_t na, const uint8_t *eb, size_t el, int32_t nt, int32_t *ovsz, int32_t *oeid) { prefault_ro(r, v1 > m1 ? v1 : m1); BpeEng *e = (BpeEng *)acquire_slab_64(sizeof(BpeEng)); if (!e) return NULL; memset(e, 0, sizeof(BpeEng)); e->mode = mode; e->bf = bf; e->ign = ign; e->n_add = na; for (int i = 0; i < 256; i++) e->base_id[i] = e->byte_fb[i] = -1; if (na > 0) { size_t ab_n = (size_t)ao[na]; e->add_buf = (uint8_t *)malloc(ab_n + 1u); e->add_off = (int32_t *)malloc(((size_t)na + 1u) * 4u); memcpy(e->add_buf, ab, ab_n); memcpy(e->add_off, ao, ((size_t)na + 1u) * 4u); for (int32_t i = 0; i < na; i++) { int32_t s0 = ao[i], ln = ao[i + 1] - s0; if (ln == 1) e->add1[ab[s0] >> 6] |= 1ULL << (ab[s0] & 63u); else if (ln == 2) e->add2e[ab[s0]][ab[s0 + 1] >> 6] |= 1ULL << (ab[s0 + 1] & 63u); else if (ln >= 3) { uint32_t h3 = ((uint32_t)ab[s0] * 131u + (uint32_t)ab[s0 + 1] * 17u + (uint32_t)ab[s0 + 2]) & 4095u; e->add2[ab[s0]][ab[s0 + 1] >> 6] |= 1ULL << (ab[s0 + 1] & 63u); e->add3[h3 >> 6] |= 1ULL << (h3 & 63u); } } } int16_t u2b[512]; for (int i = 0; i < 512; i++) u2b[i] = -1; for (int b = 0, ex = 0; b < 256; b++) u2b[((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) ? b : (256 + ex++)] = (int16_t)b; uint32_t vc = 4096u, vpow = 65536u; for (size_t p = v0; p < v1; p++) if (r[p] == ':') vc++; while (vpow < vc * 2u) vpow <<= 1; e->vm = vpow - 1u; e->va = (uint8_t *)malloc((v1 - v0) + 64u); e->vt = (VSlot *)calloc(vpow, sizeof(VSlot)); if (!e->va || !e->vt) { free_bpe_c99(e); return NULL; } uint8_t tb[16384], sb[16384]; uint32_t vp = 0; int32_t cnt = 0, mxid = 0, eid = -1; for (size_t p = v0 + 1u; p < v1;) { const uint8_t *q = (const uint8_t *)memchr(r + p, '"', v1 - p); if (!q) break; size_t nx = 0, ul = jstr(r, (size_t)(q - r) + 1u, v1, tb, sizeof(tb), &nx); if (ul == (size_t)-1) { free_bpe_c99(e); return NULL; } p = nx; while (p < v1 && (r[p] < '0' || r[p] > '9') && r[p] != '-') p++; int32_t id = (int32_t)strtol((const char *)(r + p), NULL, 10); while (p < v1 && ((r[p] >= '0' && r[p] <= '9') || r[p] == '-')) p++; cnt++; if (id + 1 > mxid) mxid = id + 1; if (el > 0 && ul == el && !memcmp(tb, eb, el)) eid = id; int32_t hb = -1, sl = to_surr(tb, ul, mode, u2b, sb, &hb); if (hb >= 0) e->byte_fb[hb] = id; if (sl <= 0) continue; for (int32_t k = 0; k + 1 < sl; k++) e->adj[sb[k]][sb[k + 1] >> 6] |= 1ULL << (sb[k + 1] & 63u); if (sl >= 4095) continue; if (sl == 1 && hb < 0) e->base_id[sb[0]] = id; uint64_t h = h_fnv2(sb, (size_t)sl, NULL, 0); uint32_t tag = ((uint32_t)(h >> 32) & 0xFFFFE000u) | 0x1000u | (uint32_t)sl; for (uint32_t i = (uint32_t)h & e->vm;; i = (i + 1u) & e->vm) if (!e->vt[i].hl) { memcpy(e->va + vp, sb, (size_t)sl); e->vt[i] = (VSlot){tag, vp, id}; vp += (uint32_t)sl; break; } } for (int b = 0; b < 256; b++) if (e->base_id[b] < 0 && bf) e->base_id[b] = e->byte_fb[b]; size_t mcap = (m1 - m0) / 8u + 64u; uint32_t *mp = (uint32_t *)malloc(mcap * 4u), nm = 0; for (size_t p = m0 + 1u; p < m1;) { while (p < m1 && r[p] != '[' && r[p] != '"' && r[p] != ']') p++; if (p >= m1 || r[p] == ']') break; if (nm >= mcap) { mcap *= 2u; mp = (uint32_t *)realloc(mp, mcap * 4u); } mp[nm++] = (uint32_t)(p - m0); if (r[p] == '[') { p++; for (int q = 0; q < 2; q++) { while (p < m1 && r[p] != '"') p++; p++; while (p < m1 && r[p] != '"') { if (r[p] == '\\') p++; p++; } p++; } while (p < m1 && r[p] != ']') p++; p++; } else { p++; while (p < m1 && r[p] != '"') { if (r[p] == '\\') p++; p++; } p++; } } uint32_t mc = 65536u; while (mc < nm * 2u + 1024u) mc <<= 1; e->mm = mc - 1u; e->mt = (MSlot *)calloc(mc, sizeof(MSlot)); if (!e->mt) { free(mp); free_bpe_c99(e); return NULL; } for (uint32_t i = 0; i < mc; i++) e->mt[i].rv = ~0ULL; MBCtx mx = {e, r, m0, m1, mp, nm, u2b, 0u}; int32_t w = nt < 1 ? 1 : (nt > 64 ? 64 : nt); pthread_t th[64]; if (nm > 0) { for (int32_t t = 1; t < w; t++) pthread_create(&th[t], NULL, mb_w, &mx); mb_w(&mx); for (int32_t t = 1; t < w; t++) pthread_join(th[t], NULL); } free(mp); *ovsz = cnt > mxid ? cnt : mxid; if (*oeid < 0) *oeid = eid; return e; } typedef struct { uint64_t rp; int32_t l, r, id; uint32_t sv; } HNd; static void hp_push(HNd *h, int32_t *sz, HNd v) { int32_t i = (*sz)++; while (i > 0) { int32_t p = (i - 1) >> 1; if (h[p].rp <= v.rp) break; h[i] = h[p]; i = p; } h[i] = v; } static HNd hp_pop(HNd *h, int32_t *sz) { HNd res = h[0], v = h[--(*sz)]; int32_t i = 0, n = *sz; for (;;) { int32_t l = (i << 1) + 1, r = l + 1, m = i; if (l < n && h[l].rp < v.rp) m = l; if (r < n && h[r].rp < (m == i ? v.rp : h[l].rp)) m = r; if (m == i) break; h[i] = h[m]; i = m; } if (n > 0) h[i] = v; return res; } static int32_t bpe_span(const BpeEng *e, int32_t *sym, int32_t n) { if (n <= 1) return n; int32_t id; if (n == 2) { if (m_get(e, sym[0], sym[1], &id) != UINT32_MAX) { sym[0] = id; return 1; } return 2; } if (n <= 64) { uint32_t rk[64]; int32_t md[64]; for (int32_t i = 0; i < n - 1; i++) rk[i] = m_get(e, sym[i], sym[i + 1], &md[i]); while (n >= 2) { uint32_t br = UINT32_MAX; int32_t bi = -1; for (int32_t i = 0; i < n - 1; i++) if (rk[i] < br) { br = rk[i]; bi = i; } if (bi < 0) break; sym[bi] = md[bi]; for (int32_t i = bi + 1; i < n - 1; i++) sym[i] = sym[i + 1]; for (int32_t i = bi + 1; i < n - 2; i++) { rk[i] = rk[i + 1]; md[i] = md[i + 1]; } n--; if (bi > 0) rk[bi - 1] = m_get(e, sym[bi - 1], sym[bi], &md[bi - 1]); if (bi < n - 1) rk[bi] = m_get(e, sym[bi], sym[bi + 1], &md[bi]); } return n; } int32_t *prv = (int32_t *)malloc((size_t)n * 12u), *nxt = prv + n, *ver = nxt + n, hsz = 0; HNd *hp = (HNd *)malloc(((size_t)n * 3u + 4u) * sizeof(HNd)); for (int32_t i = 0; i < n; i++) { prv[i] = i - 1; nxt[i] = i + 1 < n ? i + 1 : -1; ver[i] = 0; } for (int32_t i = 0; i < n - 1; i++) { uint32_t r = m_get(e, sym[i], sym[i + 1], &id); if (r != UINT32_MAX) hp_push(hp, &hsz, (HNd){((uint64_t)r << 32) | (uint32_t)i, i, i + 1, id, 0u}); } while (hsz > 0) { HNd t = hp_pop(hp, &hsz); int32_t l = t.l, r = nxt[l]; if (ver[l] < 0 || r != t.r || ver[r] < 0 || (uint32_t)(ver[l] + ver[r]) != t.sv) continue; sym[l] = t.id; ver[l]++; ver[r] = -1; int32_t rr = nxt[r]; nxt[l] = rr; if (rr >= 0) prv[rr] = l; if (prv[l] >= 0) { int32_t pl = prv[l]; uint32_t rk = m_get(e, sym[pl], sym[l], &id); if (rk != UINT32_MAX) hp_push(hp, &hsz, (HNd){((uint64_t)rk << 32) | (uint32_t)pl, pl, l, id, (uint32_t)(ver[pl] + ver[l])}); } if (nxt[l] >= 0) { int32_t nl = nxt[l]; uint32_t rk = m_get(e, sym[l], sym[nl], &id); if (rk != UINT32_MAX) hp_push(hp, &hsz, (HNd){((uint64_t)rk << 32) | (uint32_t)l, l, nl, id, (uint32_t)(ver[l] + ver[nl])}); } } int32_t k = 0; for (int32_t p = 0; p >= 0; p = nxt[p]) sym[k++] = sym[p]; free(prv); free(hp); return k; } static inline void out_app(int32_t **ob, size_t *oc, size_t *ol, const int32_t *s, int32_t w) { if (*ol + (size_t)w >= *oc) { *oc = (*oc + (size_t)w) * 2u + 64u; *ob = (int32_t *)realloc(*ob, (*oc) * 4u); } memcpy(*ob + *ol, s, (size_t)w * 4u); *ol += (size_t)w; } static inline int has_added(const BpeEng *e, const uint8_t *p, size_t n) { if (!e->n_add) return 0; for (size_t i = 0; i < n; i++) { uint8_t b0 = p[i]; if ((e->add1[b0 >> 6] >> (b0 & 63u)) & 1ULL) return 1; if (i + 1 < n) { uint8_t b1 = p[i + 1]; if ((e->add2e[b0][b1 >> 6] >> (b1 & 63u)) & 1ULL) return 1; if (i + 2 < n && ((e->add2[b0][b1 >> 6] >> (b1 & 63u)) & 1ULL)) { uint8_t b2 = p[i + 2]; uint32_t h3 = ((uint32_t)b0 * 131u + (uint32_t)b1 * 17u + (uint32_t)b2) & 4095u; if ((e->add3[h3 >> 6] >> (h3 & 63u)) & 1ULL) for (int32_t a = 0; a < e->n_add; a++) { int32_t s0 = e->add_off[a], ln = e->add_off[a + 1] - s0; if (ln >= 3 && e->add_buf[s0] == b0 && e->add_buf[s0 + 1] == b1 && e->add_buf[s0 + 2] == b2 && i + (size_t)ln <= n && !memcmp(p + i, e->add_buf + s0, (size_t)ln)) return 1; } } } } return 0; } static inline int simd_sp_swap(const uint8_t *s, uint8_t *d, size_t n, int32_t sw) { size_t i = 0; if (!simd_sp_vec(s, d, n, sw, &i)) return 0; for (; i + 8u <= n; i += 8u) { uint64_t w; memcpy(&w, s + i, 8u); if (w & 0x8080808080808080ULL) return 0; uint64_t x1 = w ^ 0x0101010101010101ULL; if ((x1 - 0x0101010101010101ULL) & ~x1 & 0x8080808080808080ULL) return 0; uint64_t xs = w ^ 0x2020202020202020ULL, ms = (~((xs | 0x8080808080808080ULL) - 0x0101010101010101ULL) & 0x8080808080808080ULL) >> 7; w ^= ms * 0x21ULL; memcpy(d + i, &w, 8u); } for (; i < n; i++) { uint8_t c = s[i]; if (c >= 128u || c == 1u) return 0; d[i] = c == 32u ? 1u : c; } return 1; } static inline int simd_ascii(const uint8_t *s, size_t n, int32_t sw) { size_t i = 0; if (!simd_asc_vec(s, n, sw, &i)) return 0; for (; i + 8u <= n; i += 8u) { uint64_t w; memcpy(&w, s + i, 8u); if (w & 0x8080808080808080ULL) return 0; } for (; i < n; i++) if (s[i] >= 128u) return 0; return 1; } static inline int is_up(uint8_t c) { return c >= 65u && c <= 90u; } static inline int is_lo(uint8_t c) { return c >= 97u && c <= 122u; } static inline int is_al(uint8_t c) { return is_up(c) || is_lo(c); } static inline int is_dg(uint8_t c) { return c >= 48u && c <= 57u; } static inline int is_ws(uint8_t c) { return c == 32u || (c >= 9u && c <= 13u); } static inline int is_nl(uint8_t c) { return c == 10u || c == 13u; } static inline int is_pn(uint8_t c) { return !is_ws(c) && !is_al(c) && !is_dg(c); } static inline size_t ct_len(const uint8_t *s, size_t i, size_t n, int ci) { if (i + 1 >= n || s[i] != 39u) return 0; uint8_t a = s[i + 1], la = (ci && is_up(a)) ? (uint8_t)(a + 32u) : a; if (i + 2 < n) { uint8_t b = s[i + 2], lb = (ci && is_up(b)) ? (uint8_t)(b + 32u) : b; if ((la == 114u && lb == 101u) || (la == 118u && lb == 101u) || (la == 108u && lb == 108u)) return 3u; } return (la == 115u || la == 116u || la == 109u || la == 100u) ? 2u : 0u; } static size_t next_piece(const uint8_t *s, size_t i, size_t n, int rk) { uint8_t c = s[i]; if (rk == 1 || rk == 2) { size_t p = (!is_nl(c) && !is_al(c) && !is_dg(c) && i + 1 < n && is_al(s[i + 1])) ? i + 1 : i; if (p < n && is_al(s[p])) { size_t q = p; while (q < n && is_up(s[q])) q++; if (q < n && is_lo(s[q])) while (q < n && is_lo(s[q])) q++; if (rk == 1) q += ct_len(s, q, n, 1); return q; } } else if (rk == 3 || rk == 4) { size_t cl = ct_len(s, i, n, 1); if (cl) return i + cl; size_t p = (!is_nl(c) && !is_al(c) && !is_dg(c) && i + 1 < n && is_al(s[i + 1])) ? i + 1 : i; if (p < n && is_al(s[p])) { while (p < n && is_al(s[p])) p++; return p; } } else if (rk == 5) { size_t cl = ct_len(s, i, n, 0); if (cl) return i + cl; size_t p = (c == 32u && i + 1 < n) ? i + 1 : i; if (p < n && is_al(s[p])) { while (p < n && is_al(s[p])) p++; return p; } if (p < n && is_dg(s[p])) { while (p < n && is_dg(s[p])) p++; return p; } if (p < n && is_pn(s[p])) { while (p < n && is_pn(s[p])) p++; return p; } } if (rk != 5 && is_dg(c)) { size_t mx = (rk == 1 || rk == 4) ? 3u : 1u, q = i + 1; while (q < n && q - i < mx && is_dg(s[q])) q++; return q; } if (rk != 5) { size_t p = (c == 32u && i + 1 < n && is_pn(s[i + 1])) ? i + 1 : (is_pn(c) ? i : n); if (p < n) { while (p < n && is_pn(s[p])) p++; while (p < n && (is_nl(s[p]) || ((rk == 1 || rk == 2) && s[p] == 47u))) p++; return p; } if (is_ws(c)) { size_t q = i, lnl = 0; while (q < n && is_ws(s[q])) { if (is_nl(s[q])) lnl = q + 1; q++; } return lnl ? lnl : ((q < n && q - i > 1u) ? q - 1u : q); } } else if (is_ws(c)) { size_t q = i; while (q < n && is_ws(s[q])) q++; return (q < n && q - i > 1u) ? q - 1u : q; } return i + 1u; } static inline int enc_bl_piece(const BpeEng *e, const uint8_t *p, size_t n, int32_t **ob, size_t *oc, size_t *ol, int32_t **sy, size_t *sc) { if (!n) return 1; int32_t tid; if (n == 1u) { if ((tid = e->base_id[p[0]]) < 0) return 0; out_app(ob, oc, ol, &tid, 1); return 1; } if (e->ign && (tid = v_get2(e, p, n, NULL, 0)) >= 0) { out_app(ob, oc, ol, &tid, 1); return 1; } if (n > *sc) { *sc = n + 64u; *sy = (int32_t *)realloc(*sy, (*sc) * 4u); } int32_t m = 0; for (size_t k = 0; k < n; k++) { if ((tid = e->base_id[p[k]]) < 0) return 0; (*sy)[m++] = tid; if (k + 1u == n || !((e->adj[p[k]][p[k + 1u] >> 6] >> (p[k + 1u] & 63u)) & 1ULL)) { out_app(ob, oc, ol, *sy, bpe_span(e, *sy, m)); m = 0; } } return 1; } typedef struct { int32_t *tok, *rid, nv, nf; int64_t *off, nt; uint8_t *flg; } ETile; typedef struct { const BpeEng *e; const uint8_t *vbm, *dat; const void *oin; int32_t o64, nr, ntl, sw, cap, ae, eid, dz; int64_t r0; ETile *tl; volatile int32_t nx; } ECtx; static void *enc_w(void *va) { ECtx *x = (ECtx *)va; const BpeEng *e = x->e; size_t sc_c = 4096u, sy_c = 4096u; uint8_t *sc = (uint8_t *)malloc(sc_c); int32_t *sy = (int32_t *)malloc(sy_c * 4u); for (;;) { int32_t t = __atomic_fetch_add(&x->nx, 1, __ATOMIC_RELAXED); if (t >= x->ntl) break; int32_t i0 = t * 64, i1 = i0 + 64 < x->nr ? i0 + 64 : x->nr, mx = i1 - i0, nv = 0, nf = 0; size_t oc = 1024u, ol = 0; int32_t *ob = (int32_t *)malloc(oc * 4u), *ri = (int32_t *)malloc(((size_t)mx + 1u) * 4u); int64_t *of = (int64_t *)malloc(((size_t)mx + 1u) * 8u); uint8_t *fl = (uint8_t *)malloc((size_t)mx + 1u); of[0] = 0; for (int32_t i = i0; i < i1; i++) { int64_t gi = x->r0 + i; if (x->vbm && !((x->vbm[gi >> 3] >> (gi & 7)) & 1u)) continue; int64_t s0 = x->o64 ? ((const int64_t *)x->oin)[gi] : ((const int32_t *)x->oin)[gi], s1 = x->o64 ? ((const int64_t *)x->oin)[gi + 1] : ((const int32_t *)x->oin)[gi + 1]; if (s1 <= s0) continue; const uint8_t *p = x->dat + s0; size_t L = (size_t)(s1 - s0), sv_ol = ol; ri[nv] = i; fl[nv] = 0; if (has_added(e, p, L)) { fl[nv] = 2u; nf++; of[++nv] = (int64_t)ol; continue; } if (e->mode == 1) { if (L > sc_c) { sc_c = L + 64u; sc = (uint8_t *)realloc(sc, sc_c); } if (L > sy_c) { sy_c = L + 64u; sy = (int32_t *)realloc(sy, sy_c * 4u); } if (!simd_sp_swap(p, sc, L, x->sw)) { fl[nv] = 2u; nf++; of[++nv] = (int64_t)ol; continue; } int32_t tid; if (e->ign && (tid = v_get2(e, sc, L, NULL, 0)) >= 0) out_app(&ob, &oc, &ol, &tid, 1); else { int32_t m = 0, bad = 0; for (size_t k = 0; k < L; k++) { int32_t id = e->base_id[sc[k]]; if (id < 0) { bad = 1; break; } sy[m++] = id; if (k + 1u == L || !((e->adj[sc[k]][sc[k + 1u] >> 6] >> (sc[k + 1u] & 63u)) & 1ULL)) { out_app(&ob, &oc, &ol, sy, bpe_span(e, sy, m)); m = 0; } } if (bad) { ol = sv_ol; fl[nv] = 2u; nf++; of[++nv] = (int64_t)ol; continue; } } } else if (simd_ascii(p, L, x->sw)) { int ok = 1; for (size_t pos = 0; pos < L;) { size_t q = next_piece(p, pos, L, e->mode - 1); if (!(ok = enc_bl_piece(e, p + pos, q - pos, &ob, &oc, &ol, &sy, &sy_c))) break; pos = q; } if (!ok) { ol = sv_ol; fl[nv] = 2u; nf++; of[++nv] = (int64_t)ol; continue; } } else { fl[nv] = 2u; nf++; of[++nv] = (int64_t)ol; continue; } if (x->cap >= 0 && (int64_t)(ol - sv_ol) > (int64_t)x->cap) ol = sv_ol + (size_t)x->cap; if (x->ae) out_app(&ob, &oc, &ol, &x->eid, 1); if (x->dz && ol == sv_ol) continue; of[++nv] = (int64_t)ol; } x->tl[t] = (ETile){ob, ri, nv, nf, of, (int64_t)ol, fl}; } free(sc); free(sy); return NULL; } int32_t encode_arrow_c99(const void *ve, const uint8_t *vbm, const void *oin, int32_t o64, int64_t r0, int32_t nr, const uint8_t *dat, size_t dlen, int32_t nt, int32_t sw, int32_t cap, int32_t ae, int32_t eid, int32_t dz, int32_t wo32, int32_t *onv, void **otok, void **oo64, void **oo32, void **orid, void **oflg, int32_t *onf) { prefault_ro(dat, dlen); int32_t ntl = (nr + 63) / 64, w = nt < 1 ? 1 : (nt > 64 ? 64 : (nt > ntl && ntl > 0 ? ntl : nt)), tnv = 0, tnf = 0, cv = 0; int64_t tnt = 0, ct = 0; ETile *tl = (ETile *)calloc((size_t)ntl + 1u, sizeof(ETile)); ECtx cx = {(const BpeEng *)ve, vbm, dat, oin, o64, nr, ntl, sw, cap, ae, eid, dz, r0, tl, 0}; pthread_t th[64]; if (ntl > 0) { for (int32_t t = 1; t < w; t++) pthread_create(&th[t], NULL, enc_w, &cx); enc_w(&cx); for (int32_t t = 1; t < w; t++) pthread_join(th[t], NULL); } for (int32_t t = 0; t < ntl; t++) { tnv += tl[t].nv; tnt += tl[t].nt; tnf += tl[t].nf; } int32_t *ft = (int32_t *)acquire_slab_64(((size_t)(tnt > 0 ? tnt : 1)) * 4u + 64u), *fr = (int32_t *)acquire_slab_64(((size_t)tnv + 1u) * 4u + 64u), *fo32 = (wo32 && !tnf && tnt < 2147483647LL) ? (int32_t *)acquire_slab_64(((size_t)tnv + 1u) * 4u + 64u) : NULL; int64_t *fo = (int64_t *)acquire_slab_64(((size_t)tnv + 1u) * 8u + 64u); uint8_t *ff = (uint8_t *)acquire_slab_64((size_t)tnv + 64u); fo[0] = 0; if (fo32) fo32[0] = 0; for (int32_t t = 0; t < ntl; t++) { if (tl[t].nt > 0) memcpy(ft + ct, tl[t].tok, (size_t)tl[t].nt * 4u); if (tl[t].nv > 0) { memcpy(fr + cv, tl[t].rid, (size_t)tl[t].nv * 4u); memcpy(ff + cv, tl[t].flg, (size_t)tl[t].nv); for (int32_t j = 0; j < tl[t].nv; j++) { int64_t v = ct + tl[t].off[j + 1]; fo[cv + j + 1] = v; if (fo32) fo32[cv + j + 1] = (int32_t)v; } } cv += tl[t].nv; ct += tl[t].nt; free(tl[t].tok); free(tl[t].rid); free(tl[t].off); free(tl[t].flg); } free(tl); *onv = tnv; *otok = ft; *oo64 = fo; *oo32 = fo32; *orid = fr; *oflg = ff; *onf = tnf; return 0; } int32_t splice_fb_c99(const int32_t *t1t, const int64_t *t1o, const uint8_t *flg, int32_t nv, const int32_t *t2t, const int64_t *t2o, int32_t cap, int32_t ae, int32_t eid, int32_t dz, int32_t wo32, int32_t sw, int32_t *onv, void **otok, void **oo64, void **oo32) { int32_t f = 0, vc = 0; int64_t tot = 0, cur = 0; for (int32_t i = 0; i < nv; i++) { if (t1o && (!flg || !flg[i])) { int64_t l = t1o[i + 1] - t1o[i]; if (!dz || l > 0) { vc++; tot += l; } } else { int64_t rl = t2o[f + 1] - t2o[f]; f++; int64_t cl = (cap >= 0 && rl > cap) ? cap : rl, ol = cl + ae; if (!dz || ol > 0) { vc++; tot += ol; } } } int32_t *dtok = (int32_t *)acquire_slab_64(((size_t)(tot > 0 ? tot : 1)) * 4u + 64u), *do32 = (wo32 && tot < 2147483647LL) ? (int32_t *)acquire_slab_64(((size_t)vc + 1u) * 4u + 64u) : NULL, big = tot > (2LL << 20), v = 0; int64_t *do64 = (int64_t *)acquire_slab_64(((size_t)vc + 1u) * 8u + 64u); if (!dtok || !do64 || (wo32 && tot < 2147483647LL && !do32)) { release_slab_64(dtok); release_slab_64(do64); release_slab_64(do32); return -1; } do64[0] = 0; if (do32) do32[0] = 0; f = 0; for (int32_t i = 0; i < nv;) { if (t1o && (!flg || !flg[i])) { int32_t j = i; while (j < nv && (!flg || !flg[j])) j++; int64_t blk = t1o[j] - t1o[i]; if (blk > 0) cp_nt(dtok + cur, t1t + t1o[i], (size_t)blk, sw, big); for (int32_t k = i; k < j; k++) { int64_t l = t1o[k + 1] - t1o[k]; if (!dz || l > 0) { cur += l; ++v; do64[v] = cur; if (do32) do32[v] = (int32_t)cur; } } i = j; } else { int64_t s = t2o[f], rl = t2o[f + 1] - s; f++; int64_t cl = (cap >= 0 && rl > cap) ? cap : rl, ol = cl + ae; if (!dz || ol > 0) { if (cl > 0) cp_nt(dtok + cur, t2t + s, (size_t)cl, sw, big); if (ae) dtok[cur + cl] = eid; cur += ol; ++v; do64[v] = cur; if (do32) do32[v] = (int32_t)cur; } i++; } } nt_fence(sw, big); *onv = vc; *otok = dtok; *oo64 = do64; *oo32 = do32; return 0; } int32_t concat_csr_c99(int32_t nc, const void *const *toks, const void *const *offs, const int32_t *nvs, int32_t sw, int32_t *onv, void **otok, void **oo64) { int32_t tnv = 0, cv = 0; int64_t tnt = 0, ct = 0; for (int32_t c = 0; c < nc; c++) { tnv += nvs[c]; tnt += ((const int64_t *)offs[c])[nvs[c]]; } int32_t *dt = (int32_t *)acquire_slab_64(((size_t)(tnt > 0 ? tnt : 1)) * 4u + 64u), big = tnt > (2LL << 20); int64_t *do64 = (int64_t *)acquire_slab_64(((size_t)tnv + 1u) * 8u + 64u); if (!dt || !do64) { release_slab_64(dt); release_slab_64(do64); return -1; } do64[0] = 0; for (int32_t c = 0; c < nc; c++) { int32_t nv = nvs[c]; const int64_t *co = (const int64_t *)offs[c]; int64_t nt = co[nv]; if (nt > 0) cp_nt(dt + ct, (const int32_t *)toks[c], (size_t)nt, sw, big); for (int32_t j = 0; j < nv; j++) do64[cv + j + 1] = ct + co[j + 1]; cv += nv; ct += nt; } nt_fence(sw, big); *onv = tnv; *otok = dt; *oo64 = do64; return 0; }"""


class _Slab:
    def __init__(self, lib: ctypes.CDLL, ptr: int | None, fn: str = "release_slab_64") -> None:
        self._f, self._p, self.addr = getattr(lib, fn), (ctypes.c_void_p(int(ptr)) if ptr else None), int(ptr or 0)

    def __del__(self) -> None:
        _ = self._f(self._p) if self._p is not None else None


def _cview(ct: Any, n: int, ptr: Any) -> np.ndarray:
    return np.ctypeslib.as_array((ct * n).from_address(int(ptr)))


def _fbuf(slab: _Slab, nbytes: int) -> pa.Buffer:
    return pa.foreign_buffer(slab.addr, nbytes, base=slab)


def _write_ipc(path: str | None, tbl: pa.Table) -> pa.Table:
    if path is not None:
        with pa.OSFile(path, "wb") as sk, pa.ipc.new_stream(sk, tbl.schema) as w:
            w.write_table(tbl)
    return tbl


def load_c99_bfd_library() -> ctypes.CDLL | None:
    with _c99_lock:
        if "lib" in _c99_state or (cc := next((f for c in ("cc", "gcc", "clang") if (f := shutil.which(c))), None)) is None:
            return _c99_state["lib"] if "lib" in _c99_state else _c99_state.setdefault("lib", None)
        ar = os.uname().machine.lower()
        opt_flag = "-O3"
        digest = hashlib.sha256((_C99_SRC + ar + cc + opt_flag).encode("utf-8")).hexdigest()[:16]
        cached_so = f"/tmp/halo_fast_bfd_{digest}.so"
        if os.path.isfile(cached_so):
            lib = ctypes.CDLL(cached_so)
        else:
            fb = [["-mavx2", "-mpclmul"]] if ar in ("x86_64", "amd64") else ([["-march=armv8-a+crypto"]] if ar in ("aarch64", "arm64") else [])
            with tempfile.TemporaryDirectory() as td:
                _, pr = Path(cp := f"{td}/b.c").write_text(_C99_SRC, encoding="utf-8"), None
                sp_tmp = f"/tmp/halo_fast_bfd_{digest}.{os.getpid()}.so"
                if not any((pr := subprocess.run([cc, opt_flag, "-pipe", *flg, "-shared", "-fPIC", "-lpthread", "-x", "c", cp, "-o", sp_tmp], capture_output=True, text=True)).returncode == 0 for flg in (["-march=native"], *fb, [])):
                    raise RuntimeError(f"C99 BFD compiler {cc} failed ({pr.returncode if pr else -1}): {pr.stderr.strip() if pr else ''}")
                os.replace(sp_tmp, cached_so)
                lib = ctypes.CDLL(cached_so)
        vp, i32, i64, sz, cp_t, pi32, pi64, psz, pvp = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_size_t, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_void_p)
        _ = [setattr(getattr(lib, nm), k, v) for nm, at, rt in (("fadvise_c99", [cp_t], None), ("acquire_slab_64", [sz], vp), ("release_slab_64", [vp], None), ("ones_i8_c99", [sz], vp), ("free_bpe_c99", [vp], None), ("plan_bfd_c99", [vp, i32, i32, i32, i32, i32, i32, i32, pi32, pi64], vp), ("execute_bfd_scatter_c99", [vp, vp, vp, i32, i32, i32, cp_t, vp, i64, pvp], i32), ("locate_vm_c99", [vp, sz, psz, psz, psz, psz], i32), ("scan_jsonl_c99", [vp, sz, cp_t, sz, i32, pi32, pvp, pvp, pvp, ctypes.POINTER(ctypes.c_uint64)], i32), ("build_bpe_c99", [vp, sz, sz, sz, sz, i32, i32, i32, vp, vp, i32, vp, sz, i32, pi32, pi32], vp), ("encode_arrow_c99", [vp, vp, vp, i32, i64, i32, vp, sz, i32, i32, i32, i32, i32, i32, i32, pi32, pvp, pvp, pvp, pvp, pvp, pi32], i32), ("splice_fb_c99", [vp, vp, vp, i32, vp, vp, i32, i32, i32, i32, i32, i32, pi32, pvp, pvp, pvp], i32), ("concat_csr_c99", [i32, pvp, pvp, pi32, i32, pi32, pvp, pvp], i32)) for k, v in (("argtypes", at), ("restype", rt))]
        return _c99_state.setdefault("lib", lib)


def resolve_worker_threads(num_proc: int | None) -> int:
    u = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(u, u if num_proc is None else max(1, int(num_proc))))


def resolve_local_text_shards(key: str) -> tuple[str, list[str]] | None:
    low, exts = key.lower(), ((".parquet", "parquet"), (".jsonl", "jsonl"), (".arrow", "arrow"))
    if glob.has_magic(key) or os.path.isfile(key):
        hits = sorted(p for p in glob.glob(key, recursive=True) if os.path.isfile(p)) if glob.has_magic(key) else [key]
        return next(((k, hits) for e, k in exts if hits and low.endswith(e)), None)
    if os.path.isdir(key) and not os.path.isfile(os.path.join(key, "dataset_dict.json")):
        if os.path.isfile(st := os.path.join(key, "state.json")):
            fs = [os.path.join(key, d["filename"]) for d in (json.loads(Path(st).read_text(encoding="utf-8")).get("_data_files") or [])]
            return ("arrow", fs) if fs and all(os.path.isfile(f) for f in fs) else None
        return next(((k, h) for e, k in exts if (h := sorted(p for p in glob.glob(os.path.join(key, f"*{e}")) if os.path.isfile(p)))), None)
    return None


def build_packed_hf_arrow_schema(large: bool) -> pa.Schema:
    it, ht = (pa.large_list(pa.int32()), "LargeList") if large else (pa.list_(pa.int32()), "List")
    f = {"input_ids": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": ht}, "seq_lengths": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "List"}}
    return pa.schema([pa.field("input_ids", it), pa.field("seq_lengths", pa.list_(pa.int32()))], metadata={b"huggingface": json.dumps({"info": {"features": f}}).encode()})


def _ipc_hdr(schema: pa.Schema, lg: bool, nb: int, nt: int, ni: int) -> bytes:
    ic, sk = (pa.LargeListArray if lg else pa.ListArray).from_arrays(pa.array([0] * 1008 + [2003], type=pa.int64() if lg else pa.int32()), pa.array([1] * 2003, type=pa.int32())), pa.BufferOutputStream()
    with pa.ipc.new_stream(sk, schema) as w:
        w.write_batch(pa.RecordBatch.from_arrays([ic, pa.ListArray.from_arrays(pa.array([0] * 1008 + [3001], type=pa.int32()), pa.array([1] * 3001, type=pa.int32()))], schema=schema))
    rbo = 8 + struct.unpack_from("<i", raw := sk.getvalue().to_pybytes(), 4)[0]
    ly = [(x, y, z, iob := (x + 1) * (8 if lg else 4), ivo := (iob + 7) & ~7, ivb := y * 4, soo := ivo + ((ivb + 7) & ~7), sob := (x + 1) * 4, svo := soo + ((sob + 7) & ~7), svb := z * 4, svo + ((svb + 7) & ~7)) for x, y, z in ((1008, 2003, 3001), (nb, nt, ni))]
    mp, hdr, p = {struct.pack("<q", a): struct.pack("<q", b) for a, b in zip(*ly, strict=True)}, bytearray(raw[rbo : rbo + 8 + struct.unpack_from("<i", raw, rbo + 4)[0]]), 8
    while p + 8 <= len(hdr):
        hit = (k := bytes(hdr[p : p + 8])) in mp
        hdr[p : p + (8 if hit else 0)], p = (mp[k] if hit else b""), p + (8 if hit else 4)
    return raw[:rbo] + bytes(hdr)


@contextlib.contextmanager
def _untruncated(bt: Tokenizer) -> Any:
    st, sp, _, _ = bt.truncation, bt.padding, bt.no_truncation(), bt.no_padding()
    try:
        yield bt
    finally:
        _ = (bt.enable_truncation(st["max_length"], stride=st.get("stride", 0), strategy=st.get("strategy", "longest_first"), direction=st.get("direction", "right")) if st else None, bt.enable_padding(direction=sp.get("direction", "right"), pad_id=sp.get("pad_id", 0), pad_type_id=sp.get("pad_type_id", 0), pad_token=sp.get("pad_token", "[PAD]"), length=sp.get("length"), pad_to_multiple_of=sp.get("pad_to_multiple_of")) if sp else None)


def _build_gt_tok(raw_bytes: bytes | None, bt: Tokenizer | None = None) -> Any:
    if _GT is None:
        return None
    gt_cls = getattr(_GT, "Tokenizer", None)
    if gt_cls is None:
        return None
    if bt is not None:
        with contextlib.suppress(Exception):
            return gt_cls(bt)
    if raw_bytes is not None:
        txt = raw_bytes.decode("utf-8")
        for meth in ("from_json", "from_str"):
            fn = getattr(gt_cls, meth, None)
            if fn is not None:
                with contextlib.suppress(Exception):
                    return fn(txt)
    return None


def _awkward_to_csr_np(res: Any) -> tuple[np.ndarray, np.ndarray]:
    if _AK is not None:
        with contextlib.suppress(Exception):
            pa_arr = _AK.to_arrow(res, extensionarray=False)
            if isinstance(pa_arr, pa.ChunkedArray):
                pa_arr = pa_arr.combine_chunks()
            offs = np.ascontiguousarray(np.asarray(pa_arr.offsets, dtype=np.int64), dtype=np.int64)
            vals = np.ascontiguousarray(np.asarray(pa_arr.values, dtype=np.int32), dtype=np.int32)
            return (vals if len(vals) else np.zeros(1, dtype=np.int32)), offs
    if hasattr(res, "layout") and hasattr(res.layout, "offsets") and hasattr(res.layout, "content"):
        vals = np.ascontiguousarray(res.layout.content.data.view(np.int32), dtype=np.int32)
        offs = np.ascontiguousarray(res.layout.offsets.data, dtype=np.int64)
        return (vals if len(vals) else np.zeros(1, dtype=np.int32)), offs
    lens = np.fromiter((len(x) for x in res), dtype=np.int64, count=len(res))
    offs = np.empty(len(lens) + 1, dtype=np.int64)
    offs[0] = 0
    np.cumsum(lens, out=offs[1:])
    flat = np.fromiter(itertools.chain.from_iterable(res), dtype=np.int32, count=int(offs[-1])) if int(offs[-1]) else np.zeros(1, dtype=np.int32)
    return flat, offs


def _try_gt(raw_bytes: bytes | None, probes: list[str], bt: Tokenizer, cfg: PreprocessingConfig, gt_pre: Any = None) -> Any:
    if _GT is None or not probes or cfg.pad_token or cfg.eos_token or cfg.bos_token or cfg.chat_template or cfg.tokenizer_backend not in ("hf", "gigatoken"):
        return None
    with contextlib.suppress(Exception), _untruncated(bt):
        gt = gt_pre if gt_pre is not None else _build_gt_tok(raw_bytes, bt)
        if gt is not None:
            ref = [e.ids for e in bt.encode_batch_fast(probes[:32], add_special_tokens=False)]
            if hasattr(gt, "encode_batch_list"):
                return gt if gt.encode_batch_list(probes[:32], parallel=False) == ref else None
            if hasattr(gt, "build_pipeline") and callable(getattr(gt, "build_pipeline", None)):
                pipe = gt.build_pipeline().source_python_strings().sink_python_awkward()
                out = _AK.to_list(pipe.run(probes[:32])) if _AK is not None else [list(x) for x in pipe.run(probes[:32])]
                if out == ref:
                    return gt
    return None


def _try_parse_gt(raw_bytes: bytes | None, cfg: PreprocessingConfig) -> Any:
    if _GT is None or raw_bytes is None or cfg.pad_token or cfg.eos_token or cfg.bos_token or cfg.chat_template or cfg.tokenizer_backend not in ("hf", "gigatoken"):
        return None
    return _build_gt_tok(raw_bytes, None)


def _tier2_csr(texts: list[str], bt: Tokenizer, th: int, gt: Any = None, src: Any = None) -> tuple[np.ndarray, np.ndarray]:
    if gt is not None and (texts or src is not None):
        with env_pinned("RAYON_NUM_THREADS", str(th)):
            if src is not None and hasattr(gt, "encode_files"):
                return _awkward_to_csr_np(gt.encode_files(src))
            if texts and hasattr(gt, "encode_batch"):
                return _awkward_to_csr_np(gt.encode_batch(texts, parallel=(th > 1)))
            if texts and hasattr(gt, "build_pipeline"):
                res = gt.build_pipeline().source_python_strings().sink_python_awkward().run(texts)
                return _awkward_to_csr_np(res)
    cf, ln = [], [0]
    with _untruncated(bt), env_pinned("RAYON_NUM_THREADS", str(th)), env_pinned("TOKENIZERS_PARALLELISM", "true" if th > 1 else "false"):
        for s in range(0, len(texts), 16384):
            ids = [e.ids for e in bt.encode_batch_fast(texts[s : s + 16384], add_special_tokens=False)]
            _ = (ln.extend(rl := [len(r) for r in ids]), cf.append(np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int32, count=tot)) if (tot := sum(rl)) else None)
    return ((cf[0] if len(cf) == 1 else np.concatenate(cf)) if cf else np.zeros(1, dtype=np.int32)), np.cumsum(np.asarray(ln, dtype=np.int64))


def _try_c99_bpe(lib: ctypes.CDLL | None, cfg: PreprocessingConfig, raw_bytes: bytes | None, eos_str: str | None, th: int = 4) -> tuple[_Slab | None, int, int | None, int]:
    if lib is None or raw_bytes is None or cfg.pad_token or cfg.eos_token or cfg.bos_token or cfg.chat_template or cfg.tokenizer_backend not in ("hf", "gigatoken"):
        return (None, 0, None, 0)
    mv, v0, v1, m0, m1 = np.frombuffer(raw_bytes, dtype=np.uint8), ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t()
    if lib.locate_vm_c99(mv.ctypes.data_as(ctypes.c_void_p), len(mv), ctypes.byref(v0), ctypes.byref(v1), ctypes.byref(m0), ctypes.byref(m1)) != 0:
        return (None, 0, None, 0)
    (a0, a1, ar), (b0, b1, br) = sorted(((int(v0.value), int(v1.value), b"{}"), (int(m0.value), int(m1.value), b"[]")))
    md, nm, pr = (doc := json.loads((raw_bytes[:a0] + ar + raw_bytes[a1:b0] + br + raw_bytes[b1:]).decode())).get("model") or {}, doc.get("normalizer"), doc.get("pre_tokenizer")
    if md.get("type") != "BPE" or md.get("dropout") or md.get("continuing_subword_prefix") or md.get("end_of_word_suffix") or (md.get("fuse_unk") and not md.get("byte_fallback")):
        return (None, 0, None, 0)
    sp_ok = (nm == {"type": "Replace", "pattern": {"String": " "}, "content": "▁"} and (pr is None or (isinstance(pr, dict) and pr.get("type") == "Split" and pr.get("pattern") == {"String": " "} and not pr.get("invert", False)))) or (nm is None and isinstance(pr, dict) and pr.get("type") == "Metaspace" and pr.get("replacement", "▁") == "▁" and (pr.get("prepend_scheme") == "never" or pr.get("add_prefix_space") is False) and not pr.get("split", False))
    bl_mode = (6 if (pr.get("type") == "ByteLevel" and not pr.get("add_prefix_space", False) and pr.get("use_regex", True)) else (_PAT_MODE.get((sts[0].get("pattern") or {}).get("Regex", ""), 0) if (pr.get("type") == "Sequence" and len(sts := (pr.get("pretokenizers") or [])) == 2 and sts[0].get("type") == "Split" and sts[0].get("behavior") == "Isolated" and not sts[0].get("invert", False) and sts[1].get("type") == "ByteLevel" and not sts[1].get("add_prefix_space", False) and not sts[1].get("use_regex", False)) else 0)) if ((nm is None or nm == {"type": "NFC"}) and not md.get("byte_fallback") and md.get("unk_token") is None and isinstance(pr, dict)) else 0
    if not (mode := (1 if sp_ok else bl_mode)):
        return (None, 0, None, 0)
    at, eb = [x for x in (doc.get("added_tokens") or []) if x.get("content")], (eos_str.encode() if isinstance(eos_str, str) else b"")
    ab_l = sorted({s.encode() for x in at for c in (str(x["content"]),) for s in ((c, c.replace("▁", " ")) if (mode == 1 and x.get("normalized", not x.get("special", False)) and " " not in c and "▁" in c) else (c,)) if s and s.isascii()})
    aid_mp, ao, ab_a, eb_a, vsz_c, eid_c = {str(x["content"]): int(x["id"]) for x in at if "id" in x}, np.asarray([0, *itertools.accumulate(len(b) for b in ab_l)], dtype=np.int32), np.frombuffer(b"".join(ab_l) or b"\x00", dtype=np.uint8), np.frombuffer(eb or b"\x00", dtype=np.uint8), ctypes.c_int32(0), ctypes.c_int32(-1)
    eid_c.value = aid_mp.get(eos_str, -1) if isinstance(eos_str, str) else -1
    ep = lib.build_bpe_c99(mv.ctypes.data_as(ctypes.c_void_p), v0.value, v1.value, m0.value, m1.value, mode, int(bool(md.get("byte_fallback"))), int(bool(md.get("ignore_merges"))), ab_a.ctypes.data_as(ctypes.c_void_p), ao.ctypes.data_as(ctypes.c_void_p), len(ab_l), eb_a.ctypes.data_as(ctypes.c_void_p), len(eb), th, ctypes.byref(vsz_c), ctypes.byref(eid_c))
    return (_Slab(lib, int(ep), "free_bpe_c99"), max(int(vsz_c.value), max((v + 1 for v in aid_mp.values()), default=0)), (int(eid_c.value) if int(eid_c.value) >= 0 else None), int(ep)) if ep else (None, 0, None, 0)


def _enc_chunk_slabs(lib: ctypes.CDLL, ep: int, arr: pa.Array, th: int, sw: int, get_bt: Any, cap: int, ae: bool, eid: int, dz: bool, wo32: bool, gt: Any = None) -> tuple[_Slab, _Slab, _Slab | None, int, int] | None:
    arr = arr if (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)) else arr.cast(pa.large_string())
    if not (n := len(arr)) or arr.null_count == n or (bufs := arr.buffers())[1] is None:
        return None
    if ep and gt is None:
        vp_v, dlen, onv, onf, ot, oo64, oo32, ori, ofl = ctypes.c_void_p(bufs[0].address if (arr.null_count and bufs[0] is not None) else 0), (bufs[2].size if bufs[2] is not None else 0), ctypes.c_int32(), ctypes.c_int32(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        lib.encode_arrow_c99(ctypes.c_void_p(ep), vp_v, ctypes.c_void_p(bufs[1].address), int(pa.types.is_large_string(arr.type)), arr.offset, n, ctypes.c_void_p(bufs[2].address if dlen > 0 else 0), dlen, th, sw, cap, int(ae), eid, int(dz), int(wo32), ctypes.byref(onv), ctypes.byref(ot), ctypes.byref(oo64), ctypes.byref(oo32), ctypes.byref(ori), ctypes.byref(ofl), ctypes.byref(onf))
        t_s, o64_s, o32_s, ri_s, fl_s, nv = _Slab(lib, ot.value), _Slab(lib, oo64.value), (_Slab(lib, oo32.value) if oo32.value else None), _Slab(lib, ori.value), _Slab(lib, ofl.value), int(onv.value)
        if not nv or not int(onf.value):
            return (t_s, o64_s, o32_s, nv, int(_cview(ctypes.c_int64, nv + 1, o64_s.addr)[-1])) if nv else None
        rv = _cview(ctypes.c_int32, nv, ri_s.addr)
        bad_idx = rv[np.flatnonzero(_cview(ctypes.c_uint8, nv, fl_s.addr) != 0)]
        fb_tx, t1_p, o1_p, fl_p = arr.take(pa.array(bad_idx, type=pa.int32())).to_pylist(), ctypes.c_void_p(t_s.addr), ctypes.c_void_p(o64_s.addr), ctypes.c_void_p(fl_s.addr)
    elif not (fb_tx := [t for t in arr.to_pylist() if isinstance(t, str) and t]):
        return None
    else:
        nv, t1_p, o1_p, fl_p = len(fb_tx), None, None, None
    ft, fo = _tier2_csr(fb_tx, get_bt(), th, gt)
    snv, sot, so64, so32 = ctypes.c_int32(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    if lib.splice_fb_c99(t1_p, o1_p, fl_p, nv, ft.ctypes.data_as(ctypes.c_void_p), fo.ctypes.data_as(ctypes.c_void_p), cap, int(ae), eid, int(dz), int(wo32), sw, ctypes.byref(snv), ctypes.byref(sot), ctypes.byref(so64), ctypes.byref(so32)) != 0:
        raise RuntimeError("C99 Tier-1/Tier-2 splice failed")
    st_s, so64_s, so32_s, fnv = _Slab(lib, sot.value), _Slab(lib, so64.value), (_Slab(lib, so32.value) if so32.value else None), int(snv.value)
    return (st_s, so64_s, so32_s, fnv, int(_cview(ctypes.c_int64, fnv + 1, so64_s.addr)[-1])) if fnv else None


def _chk(names: Any, field: str, src: str) -> int:
    if (bad := sorted(_BAD_IMG & set(names))) or field not in names:
        raise ValueError(f"The source dataset carries the image column(s) {bad}" if bad else f"text_field={field!r} names a column missing from {src} (available columns: {list(names)})")
    return list(names).index(field)


def _iter_arrow_chunks(kind: str, paths: list[str], field: str, th: int, lib: ctypes.CDLL | None) -> Any:
    _ = [lib.fadvise_c99(p.encode()) for p in paths] if lib is not None else None
    if kind in ("parquet", "arrow"):
        for p in paths:
            if kind == "parquet":
                _chk((pf := pq.ParquetFile(p)).schema_arrow.names, field, p)
                pcol = next((i for i in range(pf.metadata.num_columns) if pf.metadata.schema.column(i).path == field), -1) if pf.metadata.num_row_groups else -1
                for rg in range(pf.metadata.num_row_groups):
                    cc = pf.metadata.row_group(rg).column(pcol) if pcol >= 0 else None
                    yield from (((b.column(0), b.num_rows) for b in pf.iter_batches(batch_size=_PAGE_DOCS, row_groups=[rg], columns=[field], use_threads=(th > 1))) if (cc is not None and cc.compression in ("SNAPPY", "UNCOMPRESSED") and set(cc.encodings) <= {"PLAIN", "RLE", "BIT_PACKED"}) else ((c, len(c)) for c in pf.read_row_group(rg, columns=[field], use_threads=(th > 1)).column(0).chunks))
            else:
                with pa.OSFile(p, "rb") as f, (pa.ipc.open_file(f) if (f.read(6) == b"ARROW1", f.seek(0))[0] else pa.ipc.open_stream(f)) as rd:
                    yield from ((b.column(ix), b.num_rows) for ix, bs in ((_chk(rd.schema.names, field, p), ((rd.get_batch(i) for i in range(rd.num_record_batches)) if hasattr(rd, "num_record_batches") else rd)),) for b in bs)
        return
    sw, kb, seen, tot = 0, field.encode(), False, 0
    for p in paths:
        if raw := Path(p).read_bytes():
            if lib is not None and b'"image"' not in raw and b'"images"' not in raw:
                nr, ob, oo, ofl, h8 = ctypes.c_int32(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), (ctypes.c_uint64 * 8)()
                if lib.scan_jsonl_c99(raw, len(raw), kb, len(kb), sw, ctypes.byref(nr), ctypes.byref(ob), ctypes.byref(oo), ctypes.byref(ofl), h8) != 0:
                    raise RuntimeError(f"C99 JSONL scan failed on {p}")
                b_s, o_s, f_s, n = _Slab(lib, ob.value), _Slab(lib, oo.value), _Slab(lib, ofl.value), int(nr.value)
                if not np.any(_cview(ctypes.c_uint8, n, f_s.addr)):
                    seen, tot = True, tot + n
                    yield pa.Array.from_buffers(pa.large_string(), n, [None, _fbuf(o_s, (n + 1) * 8), _fbuf(b_s, int(_cview(ctypes.c_int64, n + 1, o_s.addr)[-1]))]), n
                    continue
            objs = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
            if bad := sorted({c for o in objs for c in (_BAD_IMG & set(o))}):
                raise ValueError(f"The source dataset carries the image column(s) {bad}")
            seen, tot = seen or any(field in o for o in objs), tot + len(objs)
            _ = (yield pa.array([v for o in objs if isinstance(v := o.get(field), str) and v], type=pa.large_string()), len(objs)) if objs else None
    if tot > 0 and not seen:
        raise ValueError(f"text_field={field!r} names a column missing from {paths[0]}")


def pack_bfd_numpy_arrow(doc_tokens: np.ndarray, doc_offsets: np.ndarray, seq_length: int, batch_rows: int = PACK_BATCH_ROWS) -> tuple[pa.Array, pa.Array]:
    all_bins, nd = [], len(doc_offsets) - 1
    for b0 in range(0, nd, batch_rows):
        if len(ne := np.flatnonzero((rl := doc_offsets[b0 + 1 : min(nd, b0 + batch_rows) + 1] - doc_offsets[b0 : min(nd, b0 + batch_rows)]) > 0)):
            cl, caps, qs, bins = np.minimum(rl[ne], seq_length).astype(np.int32), [], {}, []
            for ix in np.argsort(-cl, kind="stable").tolist():
                dl, did, ci = int(cl[ix]), b0 + int(ne[ix]), bisect.bisect_left(caps, int(cl[ix]))
                sp, bid = (caps[ci], qs[caps[ci]].pop(0)) if (hit := ci < len(caps)) else (seq_length, len(bins))
                _ = (qs.pop(sp), caps.pop(ci)) if (hit and not qs[sp]) else (bins.append([]) if not hit else None)
                bins[bid].append((did, dl))
                _ = (bisect.insort(caps, rm) if rm not in qs else None, qs.setdefault(rm, []).append(bid)) if (rm := sp - dl) > 0 else None
            all_bins.extend(bins)
    ch, sl = [doc_tokens[int(doc_offsets[i]) : int(doc_offsets[i]) + d] for bi in all_bins for i, d in bi], [d for bi in all_bins for _, d in bi]
    nt, fi = sum(sl), (np.concatenate(ch).astype(np.int32, copy=False) if ch else np.empty(0, dtype=np.int32))
    ot, clz = (np.int64, pa.LargeListArray) if nt >= 2147483647 else (np.int32, pa.ListArray)
    return clz.from_arrays(pa.array(np.asarray([0, *itertools.accumulate(sum(d for _, d in bi) for bi in all_bins)], dtype=ot)), pa.array(fi, type=pa.int32())), pa.ListArray.from_arrays(pa.array(np.asarray([0, *itertools.accumulate(len(bi) for bi in all_bins)], dtype=np.int32)), pa.array(np.asarray(sl, dtype=np.int32)))


def _compact_np(fl: np.ndarray, of: np.ndarray, ae: bool, eid: int, ml: int, tm: int) -> tuple[np.ndarray, np.ndarray]:
    pc, ea = ((ml - 1 if ae else ml) if tm == 1 else (ml if tm == 2 else -1)), np.array([eid], dtype=np.int32)
    kp = [r for s0, s1 in itertools.pairwise(of.tolist()) if len(r := (np.concatenate((sl, ea)) if ((sl := fl[s0 : (s0 + pc if 0 <= pc < s1 - s0 else s1)]) is not None and ae and (tm != 2 or s1 - s0 < ml)) else sl))]
    return (np.concatenate(kp) if kp else np.empty(0, dtype=np.int32)), np.asarray([0, *itertools.accumulate(len(r) for r in kp)], dtype=np.int64)


def _run_bfd_c99(lib: ctypes.CDLL, toks_ptr: int, offs_ptr: int, nv: int, ml: int, ae: bool, de: int, eid: int, th: int, sw: int, apath: str | None = None) -> Any:
    st4, ott, ob = (ctypes.c_int32 * 4)(), ctypes.c_int64(0), (ctypes.c_void_p * 4)()
    if not (h := lib.plan_bfd_c99(ctypes.c_void_p(offs_ptr), nv, ml, PACK_BATCH_ROWS, int(ae), de, th, sw, st4, ctypes.byref(ott))):
        raise RuntimeError("C99 Radix-3 BFD planning failed")
    lg, nb, nt, ni, schema = bool(st4[3]), int(st4[1]), int(ott.value), int(st4[2]), build_packed_hf_arrow_schema(bool(st4[3]))
    hdr = _ipc_hdr(schema, lg, nb, nt, ni) if (apath is not None and int(st4[0])) else b""
    if lib.execute_bfd_scatter_c99(ctypes.c_void_p(h), ctypes.c_void_p(toks_ptr), ctypes.c_void_p(offs_ptr), eid, th, sw, apath.encode() if hdr else None, hdr or None, 0 if apath is None else (len(hdr) if hdr else -1), ob) != 0:
        raise RuntimeError("C99 Radix-3 BFD scatter failed")
    if apath is not None:
        return schema, (nb if hdr else 0)
    ic = (pa.LargeListArray if lg else pa.ListArray).from_arrays(pa.Array.from_buffers(pa.int64() if lg else pa.int32(), nb + 1, [None, _fbuf(_Slab(lib, ob[1]), (nb + 1) * (8 if lg else 4))]), pa.Array.from_buffers(pa.int32(), nt, [None, _fbuf(_Slab(lib, ob[0]), nt * 4)]))
    return pa.RecordBatch.from_arrays([ic, pa.ListArray.from_arrays(pa.Array.from_buffers(pa.int32(), nb + 1, [None, _fbuf(_Slab(lib, ob[3]), (nb + 1) * 4)]), pa.Array.from_buffers(pa.int32(), ni, [None, _fbuf(_Slab(lib, ob[2]), ni * 4)]))], schema=schema)


def _c99_pack_to_record_batch(lib: ctypes.CDLL, toks_ptr: int, offs_ptr: int, num_docs: int, seq_length: int, threads: int) -> pa.RecordBatch:
    if 1 <= seq_length <= 131072:
        return _run_bfd_c99(lib, toks_ptr, offs_ptr, num_docs, seq_length, False, 0, 0, threads, 0)
    ic, sc = pack_bfd_numpy_arrow(_cview(ctypes.c_int32, max(1, int((of := _cview(ctypes.c_int64, num_docs + 1, offs_ptr))[-1])), toks_ptr), of, seq_length)
    return pa.RecordBatch.from_arrays([ic, sc], schema=build_packed_hf_arrow_schema(pa.types.is_large_list(ic.type)))


def _rb_unpacked(lib: ctypes.CDLL, t_s: _Slab, o64_s: _Slab, o32_s: _Slab | None, nv: int, nt: int, lg: bool) -> pa.RecordBatch:
    m_s, clz, rb_s = _Slab(lib, lib.ones_i8_c99(nt)), (pa.LargeListArray if lg else pa.ListArray), _UNPACKED_SCH[int(lg)]
    oa = pa.Array.from_buffers(pa.int64(), nv + 1, [None, _fbuf(o64_s, (nv + 1) * 8)]) if lg else (pa.Array.from_buffers(pa.int32(), nv + 1, [None, _fbuf(o32_s, (nv + 1) * 4)]) if o32_s is not None else pa.array(_cview(ctypes.c_int64, nv + 1, o64_s.addr).astype(np.int32), type=pa.int32()))
    return pa.RecordBatch.from_arrays([clz.from_arrays(oa, pa.Array.from_buffers(pa.int32(), nt, [None, _fbuf(t_s, nt * 4)])), clz.from_arrays(oa, pa.Array.from_buffers(pa.int8(), nt, [None, _fbuf(m_s, nt)]))], schema=rb_s)


def can_bake_local_packed_text_parquet(input_key: str, test_size: float | None, config: PreprocessingConfig) -> bool:
    return not config.is_vlm and config.mode == "text" and config.tokenizer_backend == "hf" and config.pack_sequences and config.packing_strategy == "bfd" and config.num_shards == 1 and not config.train_on_completions_only and test_size is None and resolve_local_text_shards(input_key) is not None


def _resolve_hf_cache_file(model_id: str, filename: str, rev: str | None = None) -> str:
    """Resolve a local or cached HF Hub file path via pure os.path before falling back to hf_hub_download."""
    if os.path.isdir(model_id):
        cand = os.path.join(model_id, filename)
        return cand if os.path.isfile(cand) else ""
    if "/" not in model_id or os.path.exists(model_id):
        return ""
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    hub_dir = os.environ.get("HF_HUB_CACHE") or os.path.join(hf_home, "hub")
    repo_dir = os.path.join(hub_dir, "models--" + model_id.replace("/", "--"))
    snaps_dir = os.path.join(repo_dir, "snapshots")
    if os.path.isdir(snaps_dir):
        if rev:
            cand = os.path.join(snaps_dir, rev, filename)
            if os.path.isfile(cand):
                return cand
            ref_file = os.path.join(repo_dir, "refs", rev)
            if os.path.isfile(ref_file):
                with contextlib.suppress(OSError):
                    snap = Path(ref_file).read_text(encoding="utf-8").strip()
                    cand = os.path.join(snaps_dir, snap, filename)
                    if os.path.isfile(cand):
                        return cand
        else:
            ref_main = os.path.join(repo_dir, "refs", "main")
            if os.path.isfile(ref_main):
                with contextlib.suppress(OSError):
                    snap = Path(ref_main).read_text(encoding="utf-8").strip()
                    cand = os.path.join(snaps_dir, snap, filename)
                    if os.path.isfile(cand):
                        return cand
            with contextlib.suppress(OSError):
                for snap in sorted(os.listdir(snaps_dir), reverse=True):
                    cand = os.path.join(snaps_dir, snap, filename)
                    if os.path.isfile(cand):
                        return cand
    with contextlib.suppress(Exception):
        return hf_hub_download(model_id, filename, revision=rev, local_files_only=True)
    return ""


def _hub_tok_pair(md: str, rev: str | None) -> tuple[str, str]:
    return (_resolve_hf_cache_file(md, "tokenizer.json", rev), _resolve_hf_cache_file(md, "tokenizer_config.json", rev))


def bake_local_packed_text_parquet(input_key: str, staged_output_dir: str, config: PreprocessingConfig, tokenizer_loader: Any) -> PreprocessedDatasetMetadata:
    if (res := resolve_local_text_shards(input_key)) is None:
        raise FileNotFoundError(f"No readable Parquet, JSONL, or Arrow shards at {input_key}")
    (kind, paths), th, sw, (tj, tc_p) = res, resolve_worker_threads(config.num_proc), 0, _hub_tok_pair(config.model_name_or_path, getattr(config, "model_revision", None))
    raw_tj, tc = (Path(tj).read_bytes() if (tj and os.path.isfile(tj)) else None), (json.loads(Path(tc_p).read_text(encoding="utf-8")) if (tc_p and os.path.isfile(tc_p)) else None)
    unp = bool(raw_tj is not None and tc is not None and not tc.get("auto_map") and getattr(tokenizer_loader, "__name__", "") == "load_tokenizer")
    es = (er.get("content") if isinstance(er := tc.get("eos_token"), dict) else er) if unp else None
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_lib = pool.submit(load_c99_bfd_library)
        f_tok = pool.submit(Tokenizer.from_file if unp else tokenizer_loader, tj if unp else config)
        f_gt = pool.submit(_try_parse_gt, raw_tj, config) if unp else None
        lib, bt_obj = f_lib.result(), f_tok.result()
        gt_pre = f_gt.result() if f_gt is not None else None
    if unp and (es is None or bt_obj.token_to_id(es) is not None):
        bt_l, vsz, eid0 = [bt_obj], max(bt_obj.get_vocab_size(True), max((int(k) + 1 for k in (tc.get("added_tokens_decoder") or {})), default=0)), (bt_obj.token_to_id(es) if isinstance(es, str) else None)
    else:
        if (bt0 := getattr(tok := (tokenizer_loader(config) if unp else bt_obj), "_tokenizer", None) or getattr(tok, "backend_tokenizer", None)) is None:
            raise TypeError(f"Fast text bake requires a fast tokenizer backend, got {type(tok).__name__}")
        bt_l, vsz, eid0, raw_tj = [bt0], len(tok), tok.eos_token_id, raw_tj or (bt0.to_str().encode() if type(getattr(tok, "_wrapped", tok)).__module__.startswith("transformers.") else None)
    ae, eid, tdir, aname, _ = bool(config.append_eos and eid0 is not None), int(eid0 or 0), os.path.join(staged_output_dir, "train"), "data-00000-of-00001.arrow", os.makedirs(os.path.join(staged_output_dir, "train"), exist_ok=True)
    apath, schema, tot_rows, nbins = os.path.join(tdir, aname), build_packed_hf_arrow_schema(False), 0, 0
    logger.info("[tokenizing and packing train] Main (rank 0)...")
    if lib is not None and config.max_length <= 131072:
        pfs = [(p, pq.ParquetFile(p)) for p in paths] if (kind == "parquet" and _GT is not None) else []
        tot_rows = sum(pf.metadata.num_rows for p, pf in pfs if _chk(pf.schema_arrow.names, config.text_field, p) >= 0)
        probes = list(itertools.islice((v for _, pf in pfs if pf.metadata.num_rows > 0 for b in pf.iter_batches(batch_size=64, columns=[config.text_field]) for v in b.column(0).to_pylist() if isinstance(v, str) and v), 32))
        if (gt := _try_gt(raw_tj, probes, bt_l[0], config, gt_pre)) is not None and hasattr(_GT, "ParquetFileSource") and hasattr(gt, "encode_files"):
            logger.info("[fast_arrow_bfd tier] gigatoken_files model=%s", config.model_name_or_path)
            t_all, o_all = _tier2_csr([], bt_l[0], th, gt, _GT.ParquetFileSource(paths, column=config.text_field))
            schema, nbins = _run_bfd_c99(lib, t_all.ctypes.data, o_all.ctypes.data, len(o_all) - 1, config.max_length, ae, 1, eid, th, sw, apath)
        elif gt is not None and kind == "parquet" and hasattr(gt, "build_pipeline"):
            logger.info("[fast_arrow_bfd tier] gigatoken_awkward_parquet model=%s", config.model_name_or_path)
            tx_all = [t for p in paths for t in pq.read_table(p, columns=[config.text_field], use_threads=(th > 1)).column(0).to_pylist() if isinstance(t, str) and t]
            if tx_all:
                t_all, o_all = _tier2_csr(tx_all, bt_l[0], th, gt)
                schema, nbins = _run_bfd_c99(lib, t_all.ctypes.data, o_all.ctypes.data, len(o_all) - 1, config.max_length, ae, 1, eid, th, sw, apath)
        else:
            eng_own, _, _, ep = _try_c99_bpe(lib, config, raw_tj, es if isinstance(es, str) else None, th)
            logger.info("[fast_arrow_bfd tier] c99_bpe_ep=%s gt=%s model=%s", bool(ep), _GT is not None, config.model_name_or_path)
            tot_rows, parts = 0, [g for arr, rw in _iter_arrow_chunks(kind, paths, config.text_field, th, lib) if (tot_rows := tot_rows + rw) >= 0 and (g := _enc_chunk_slabs(lib, ep, arr, th, sw, lambda: bt_l[0], -1, False, 0, False, False)) is not None]
            if parts:
                cnv, cot, coo = ctypes.c_int32(), ctypes.c_void_p(), ctypes.c_void_p()
                if (nc := len(parts)) > 1 and lib.concat_csr_c99(nc, (ctypes.c_void_p * nc)(*(p[0].addr for p in parts)), (ctypes.c_void_p * nc)(*(p[1].addr for p in parts)), (ctypes.c_int32 * nc)(*(p[3] for p in parts)), sw, ctypes.byref(cnv), ctypes.byref(cot), ctypes.byref(coo)) != 0:
                    raise RuntimeError("C99 CSR chunk concatenation failed")
                t_all, o_all, nv_all, _ = (parts[0][0], parts[0][1], parts[0][3], None) if nc == 1 else (_Slab(lib, cot.value), _Slab(lib, coo.value), int(cnv.value), parts.clear())
                schema, nbins = _run_bfd_c99(lib, t_all.addr, o_all.addr, nv_all, config.max_length, ae, 0, eid, th, sw, apath)
    elif (txs := [t for arr, rw in _iter_arrow_chunks(kind, paths, config.text_field, th, None) if (tot_rows := tot_rows + rw) >= 0 for t in arr.to_pylist() if isinstance(t, str) and t]) and len((cp := _compact_np(*_tier2_csr(txs, bt_l[0], th, _try_gt(raw_tj, txs[:32], bt_l[0], config, gt_pre)), ae, eid, config.max_length, 2))[1]) > 1:
        ic, sc = pack_bfd_numpy_arrow(cp[0], cp[1], config.max_length, PACK_BATCH_ROWS)
        schema, nbins = build_packed_hf_arrow_schema(pa.types.is_large_list(ic.type)), len(ic)
        _write_ipc(apath, pa.Table.from_batches([pa.RecordBatch.from_arrays([ic, sc], schema=schema)], schema=schema))
    if not nbins:
        raise ValueError(f"Every example in the 'train' split was dropped during tokenization ({tot_rows} → 0). Check text_field={config.text_field!r}.")
    logger.info("[tokenizing and packing train] Main (rank 0) completed")
    meta = PreprocessedDatasetMetadata(model_name=config.model_name_or_path, tokenizer_vocab_size=vsz, max_length=config.max_length, packed=True, packing_strategy=config.packing_strategy, total_train_examples=nbins, config=asdict(config))
    hf_f, fp = json.loads(schema.metadata[b"huggingface"].decode())["info"]["features"], hashlib.md5(f"{meta.model_name}:{nbins}:{meta.max_length}".encode()).hexdigest()[:16]
    _ = [Path(pt_f).write_text(json.dumps(doc, indent=2), encoding="utf-8") for pt_f, doc in ((os.path.join(staged_output_dir, "dataset_dict.json"), {"splits": ["train"]}), (os.path.join(tdir, "dataset_info.json"), {"citation": "", "description": "", "features": hf_f, "homepage": "", "license": ""}), (os.path.join(tdir, "state.json"), {"_data_files": [{"filename": aname}], "_fingerprint": fp, "_format_columns": None, "_format_kwargs": {}, "_format_type": None, "_output_all_columns": False, "_split": None}), (os.path.join(staged_output_dir, METADATA_FILE), asdict(meta)))]
    return meta


def tokenize_text_table_to_arrow(arrow_table: pa.Table, tokenizer: Any, config: PreprocessingConfig, output_arrow_path: str | None = None) -> pa.Table:
    if (bt := getattr(tokenizer, "_tokenizer", None) or getattr(tokenizer, "backend_tokenizer", None)) is None:
        raise TypeError(f"Fast text tokenization requires a fast tokenizer backend, got {type(tokenizer).__name__}")
    empty = pa.table({"input_ids": pa.array([], pa.list_(pa.int32())), "attention_mask": pa.array([], pa.list_(pa.int8()))})
    if not arrow_table.num_rows:
        return _write_ipc(output_arrow_path, empty)
    th, sw, lib, ae, eid = resolve_worker_threads(config.num_proc), 0, load_c99_bfd_library(), bool(config.append_eos and tokenizer.eos_token_id is not None), int(tokenizer.eos_token_id or 0)
    cap, tj, base_tok = (-1 if config.pack_sequences else ((config.max_length - 1) if ae else config.max_length)), _hub_tok_pair(config.model_name_or_path, getattr(config, "model_revision", None))[0], getattr(tokenizer, "_wrapped", tokenizer)
    raw_tj = (Path(tj).read_bytes() if (tj and os.path.isfile(tj)) else bt.to_str().encode()) if type(base_tok).__module__.startswith("transformers.") else None
    gt = _try_gt(raw_tj, [s for s in arrow_table.column(config.text_field).slice(0, 64).to_pylist() if isinstance(s, str) and s][:32], bt, config)
    if lib is None:
        f_np, o_np = _compact_np(*_tier2_csr(tx, bt, th, gt), ae, eid, config.max_length, 0 if config.pack_sequences else 1) if (tx := [t for t in arrow_table.column(config.text_field).to_pylist() if isinstance(t, str) and t]) else (np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int64))
        lg, nt = (int(o_np[-1]) >= 2147483647), int(o_np[-1])
        return _write_ipc(output_arrow_path, empty if len(o_np) <= 1 else pa.table({"input_ids": (clz := pa.LargeListArray if lg else pa.ListArray).from_arrays(oa := pa.array(o_np if lg else o_np.astype(np.int32), type=pa.int64() if lg else pa.int32()), pa.array(f_np, type=pa.int32())), "attention_mask": clz.from_arrays(oa, pa.array(np.ones(nt, dtype=np.int8), type=pa.int8()))}))
    eng_own, _, _, ep = (None, 0, None, 0) if gt is not None else _try_c99_bpe(lib, config, raw_tj, None, th)
    fd, fpos, pend, parts, sok = (os.open(output_arrow_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o666) if (sok0 := output_arrow_path is not None) else -1), [0], None, [], sok0

    def _pw(rb: pa.RecordBatch, first: bool) -> None:
        with pa.ipc.new_stream(sk := pa.BufferOutputStream(), rb.schema) as w:
            w.write_batch(rb)
        vw = np.frombuffer((raw := sk.getvalue().to_pybytes()[:-8])[0 if first else (8 + struct.unpack_from("<i", raw, 4)[0]) :], dtype=np.uint8)
        while len(vw):
            vw, fpos[0] = vw[(nw := os.pwrite(fd, vw, fpos[0])) :], fpos[0] + nw

    try:
        with ThreadPoolExecutor(max_workers=1) as wp:
            for ch in arrow_table.column(config.text_field).chunks:
                if (got := _enc_chunk_slabs(lib, ep, ch, th, sw, lambda: bt, cap, ae, eid, True, True, gt)) is not None and parts.append(got) is None and (sok := (sok and got[4] < 2147483647)):
                    _ = (pend.result() if pend is not None else None, pend := wp.submit(_pw, _rb_unpacked(lib, *got, False), len(parts) == 1))
            _ = (pend.result() if pend is not None else None, os.pwrite(fd, b"\xff\xff\xff\xff\x00\x00\x00\x00", fpos[0]) if (sok and parts) else None)
    finally:
        os.close(fd) if fd >= 0 else None
    tbl = pa.Table.from_batches(rbs := [_rb_unpacked(lib, *p, sum(q[4] for q in parts) >= 2147483647) for p in parts], schema=rbs[0].schema) if parts else empty
    return _write_ipc(output_arrow_path if (not sok or sum(p[4] for p in parts) >= 2147483647 or not parts) else None, tbl)
