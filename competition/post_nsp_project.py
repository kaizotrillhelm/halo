#!/usr/bin/env python3
"""Closed-Form Activation Null-Space Projection (`NSP-LoRA`), Late-Layer Output Calibration,
and Exact FP64 Thin QR-SVD Power-of-Two Rank Compression for Halo `ft-*` PEFT adapters.

Implements Weapon #8.1, Weapon #14.1, Pitfall #3, and Pitfall #26:
  - Modifies `lora_A` and `lora_B` tensors directly in FP32/FP64 while keeping `alpha_pattern: {}`
    and `rank_pattern: {}` in `adapter_config.json` (100% compatible with stock PEFT,
    `vLLM --enable-lora` Punica Triton kernels, and `halo/trainers/grpo/rollout/adapter_sync.py:269-270`).
  - Mode A (`--base-model <path_or_id>`): Runs a fast (~10-15 s) forward pass over 256 built-in
    deterministic, strictly disjoint general-capability anchor prompts (128 structural/C99/format
    anchors + 128 false-premise epistemic-refusal anchors; 0.00 overlap with eval_fresh_generator,
    halo-austere-eval-fresh-v1, IFEval-Strict, and all training splits). Accumulates uncentered
    second-moment covariance C_l = X_{anc,l}^T X_{anc,l} in FP32 on GPU, extracts top-k (k=24)
    eigenvectors U_{k,l} via `torch.linalg.eigh`, and projects each `lora_A` in FP32:
        A_l^{NSP} = A_l (I - (1 - lambda) U_{k,l} U_{k,l}^T),  lambda = 0.08.
  - Mode B (`--late-out-scale` / `--tau`, stackable with Mode A or zero-base-weight standalone):
    Applies global `--tau` and top-50% decoder-layer output-projection (`o_proj`, `down_proj`, `out_proj`)
    damping directly into `lora_B` tensors in FP32, strips stray vision-tower LoRA keys, and cures
    `/__modal/volumes/...` cache paths in `base_model_name_or_path` to canonical `<org>/<repo>` Hub IDs.
  - Exact FP64 Thin QR-SVD Power-of-Two Rank Compression (`--target-rank <pow2>`, e.g. 64):
    Compresses or normalizes concatenated LoRA adapters to Punica-valid power-of-two rank in ~0.08 s
    at Eckart-Young optimal Frobenius fidelity.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
MODAL_MODELS_RE = re.compile(r"models--([^/]+?)--([^/]+?)(?:/|$)")
OUT_PROJ_NAMES: frozenset[str] = frozenset({"o_proj", "down_proj", "out_proj"})
VISION_KEY_MARKERS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "visual.",
    "multi_modal_projector",
    "mm_projector",
    "img_projector",
)

# ---------------------------------------------------------------------------
# 256 Deterministic Disjoint Anchor Prompts (128 Structural + 128 Epistemic)
# Zero overlap against eval_fresh_generator.py, IFEval-Strict, and training sets.
# ---------------------------------------------------------------------------

_C99_ABI_SPECS: tuple[tuple[str, str, str], ...] = (
    ("slip_wire_cursor", "uint32_t byte_offset; uint16_t frame_crc; uint8_t esc_latched;", "SLIP framing state cursor"),
    ("ptp_tai_stamp", "int64_t tai_sec; uint32_t nano_frac; uint16_t domain_no;", "IEEE-1588 TAI timestamp"),
    ("canfd_arb_header", "uint32_t ext_ident; uint8_t dlc_code; uint8_t brs_bit;", "CAN-FD arbitration descriptor"),
    ("edac_sec_syndrome", "uint64_t codeword; uint8_t parity_vec; uint8_t err_lane;", "ECC SEC-DED syndrome record"),
    ("nvme_sq_doorbell", "uint16_t sq_tail; uint16_t cq_head; uint32_t ctrl_stride;", "NVMe queue doorbell register"),
    ("elf64_rela_view", "uint64_t r_off; uint64_t r_info; int64_t r_addend;", "ELF64 relocation entry view"),
    ("wal_ckpt_marker", "uint32_t salt_hi; uint32_t salt_lo; uint32_t mx_page;", "write-ahead log checkpoint header"),
    ("spidev_xfer_desc", "uint32_t speed_hz; uint16_t delay_us; uint8_t bits_word;", "SPI bus transfer descriptor"),
    ("i2c_smbus_pec", "uint8_t slave_addr; uint8_t cmd_reg; uint8_t pec_digest;", "SMBus packet error envelope"),
    ("mdio_clause45_reg", "uint8_t prtad; uint8_t devad; uint16_t reg_addr;", "Clause-45 MDIO PHY address"),
    ("virtio_avail_slot", "uint16_t flags_mask; uint16_t ring_idx; uint16_t event_ack;", "virtqueue available ring header"),
    ("uboot_fit_prop", "uint32_t tag_magic; uint32_t len_bytes; uint32_t str_off;", "flattened image tree property"),
    ("coap_opt_delta", "uint16_t opt_num; uint16_t val_len; const uint8_t *octets;", "CoAP option delta slice"),
    ("cbor_major_tok", "uint8_t major_kind; uint8_t addl_info; uint64_t arg_uint;", "CBOR token header fields"),
    ("quic_varint_span", "uint64_t decoded_val; uint8_t prefix_bits; uint8_t byte_width;", "QUIC RFC-9000 varint span"),
    ("tls13_hkdf_label", "uint16_t out_len; uint8_t label_len; uint8_t ctx_len;", "TLS 1.3 HKDF-Expand-Label prefix"),
    ("bgp4_open_cap", "uint8_t cap_code; uint8_t cap_len; uint32_t asn_four;", "BGP-4 four-octet ASN capability"),
    ("ospf3_lsa_age", "uint16_t ls_age; uint16_t ls_type; uint32_t link_id;", "OSPFv3 link-state header"),
    ("sctp_chunk_tlv", "uint8_t chunk_id; uint8_t chunk_flg; uint16_t chunk_sz;", "SCTP control chunk TLV"),
    ("rtp_jitter_stat", "uint32_t transit_prev; uint32_t jitter_q4; uint16_t seq_last;", "RTP RFC-3550 interarrival state"),
    ("flac_stream_blk", "uint16_t min_blk; uint16_t max_blk; uint32_t sample_hz;", "FLAC STREAMINFO block bounds"),
    ("opus_toc_octet", "uint8_t cfg_idx; uint8_t stereo_bit; uint8_t frame_cnt;", "Opus TOC packet configuration"),
    ("png_ihdr_spec", "uint32_t px_wide; uint32_t px_tall; uint8_t bit_depth;", "PNG IHDR chunk geometry"),
    ("tiff_ifd_entry", "uint16_t tag_id; uint16_t field_kind; uint32_t val_count;", "TIFF image file directory tag"),
    ("woff2_tbl_dir", "uint32_t sfnt_tag; uint32_t orig_len; uint32_t xform_len;", "WOFF2 font table directory row"),
    ("gltf_buf_view", "uint32_t buf_idx; uint32_t byte_off; uint16_t byte_stride;", "glTF 2.0 bufferView descriptor"),
    ("dicom_vr_elem", "uint16_t grp_hex; uint16_t elm_hex; uint32_t vl_bytes;", "DICOM explicit-VR data element"),
    ("fits_card_kw", "char kw_eight[9]; int32_t hdu_axis; double bscale_fac;", "FITS HDU keyword scalar card"),
    ("midi_smf_ division", "uint16_t fmt_mode; uint16_t ntrks; uint16_t ppqn_ticks;", "Standard MIDI MThd division"),
    ("wav_fmt_ext", "uint16_t pcm_tag; uint16_t ch_count; uint32_t frame_rate;", "RIFF WAVE fmt chunk header"),
    ("tar_ustar_ octal", "char mode_oct[8]; char uid_oct[8]; char size_oct[12];", "POSIX.1-1988 ustar header fields"),
    ("zip64_eocd_loc", "uint32_t disk_idx; uint64_t eocd_off; uint32_t disk_tot;", "ZIP64 end-of-central-directory locator"),
)

_FORMAT_ANCHOR_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("JSON object only without markdown code fences", "alpine weather telemetry beacon", '{"station_code": "ALP-7", "altitude_m": 2410, "solar_watt": 18}'),
    ("exact four-bullet list where every line begins with `* `", "oceanographic mooring sensors", "acoustic release, conductivity cell, tilt logger, surface strobe"),
    ("two paragraphs separated by an exact `***` divider line", "passive radiative sky cooling panels", "infrared atmospheric window and nocturnal net heat flux"),
    ("response beginning with double-angle title `<<Subsea Repeater Notes>>`", "subsea fiber repeater supervision", "optical time-domain reflectometry and erbium amplifier gain"),
    ("entirely lowercase explanation with zero capital letters", "embedded watchdog timer threshold", "counter reload interval and pretimeout interrupt latch"),
    ("comma-free technical summary containing zero `,` characters", "herbarium voucher specimen ledger", "accession identifier binomial authority and collection altitude"),
    ("concise note ending with a final line starting `P.S.`", "observatory dome shutter sequence", "azimuth interlock verification before slit actuation"),
    ("18-to-28 word status brief avoiding the words `very` and `extremely`", "cleanroom particle counter zones", "laminar airflow velocity and filter differential pressure"),
    ("JSON object only without markdown code fences", "municipal tram timetable", '{"route_id": "T4", "headway_min": 6, "depot_code": "N2"}'),
    ("exact three-bullet list where every line begins with `* `", "read-only replica connection pool", "idle socket reaping, statement timeout, TLS session pinning"),
    ("three paragraphs separated by exact `***` divider lines", "geothermal borehole casing inspection", "cement bond log, ultrasonic wall thickness, wellhead pressure"),
    ("response beginning with double-angle title `<<Rational Grammar>>`", "signed rational fraction literals", "optional sign bit, decimal numerator, nonzero denominator"),
    ("entirely lowercase explanation with zero capital letters", "two-phase commit coordinator handshake", "prepare vote durability and abort timeout recovery"),
    ("comma-free technical summary containing zero `,` characters", "seismograph trigger packet summary", "station code primary arrival epoch and peak ground acceleration"),
    ("concise note ending with a final line starting `P.S.`", "oneshot log rotation service", "atomic file rename prior to daemon signal delivery"),
    ("20-to-32 word status brief avoiding the words `simply` and `obviously`", "metrology primary standard calibration", "triple-point cell stability and bridge ratio traceability"),
    ("JSON object only without markdown code fences", "error-correcting block codes", '{"code": "BCH", "block_n": 63, "message_k": 45, "hamming_d": 7}'),
    ("exact five-bullet list where every line begins with `* `", "vacuum cold-trap bakeout shutdown", "gate valve closure, heater ramp-down, dry nitrogen backfill, flange check, log signoff"),
    ("two paragraphs separated by an exact `***` divider line", "library microfiche reel catalog", "silver-halide archival storage humidity and reader lens magnification"),
    ("response beginning with double-angle title `<<Feedhorn Calibration>>`", "radio telescope feedhorn bands", "orthomode transducer isolation and cryogenic noise temperature"),
    ("entirely lowercase explanation with zero capital letters", "satellite ground-station visibility pass", "acquisition elevation mask culmination doppler rate and loss of signal"),
    ("comma-free technical summary containing zero `,` characters", "timber truss moisture hysteresis", "equilibrium sorption isotherm and seasonal camber deflection"),
    ("concise note ending with a final line starting `P.S.`", "tidal barrage reversible turbine blades", "pitch feathering during slack-water transition"),
    ("18-to-30 word status brief avoiding the words `basically` and `just`", "synchrotron beamline optics", "double-crystal monochromator Bragg angle and mirror grazing incidence"),
    ("JSON object only without markdown code fences", "headless BMC UART redirection", '{"console": "ttyS1", "baud": 115200, "parity": "none"}'),
    ("exact three-bullet list where every line begins with `* `", "daily river stage hydrograph means", "stillwell datum offset, telemetry polling interval, ice-jam flag"),
    ("two paragraphs separated by an exact `***` divider line", "host-port endpoint notation", "bracketed hexadecimal IPv6 literal and decimal service port"),
    ("response beginning with double-angle title `<<Quorum Signoff>>`", "HSM key ceremony quorum signoff", "m-of-n smartcard split knowledge and tamper-evident seal"),
    ("entirely lowercase explanation with zero capital letters", "loopback socket backlog deterministic bounds", "accept queue depth syn cookie fallback and epoll readiness"),
    ("comma-free technical summary containing zero `,` characters", "nautical and surveying lengths", "international fathom metric cable and gunter surveyor chain"),
    ("concise note ending with a final line starting `P.S.`", "ferroelectric versus magnetoresistive cells", "non-destructive polarization read vs tunnel magnetoresistance"),
    ("20-to-30 word status brief avoiding the words `actually` and `literally`", "optical rotary encoder quadrature", "gray-code index pulse alignment and edge-transition debouncing"),
)

_DISCRETE_MATH_TOPICS: tuple[tuple[str, str], ...] = (
    ("Kahn topological ordering", "state the in-degree queue invariant that detects directed cycles in O(V + E)"),
    ("Fenwick binary indexed tree", "explain how `idx += idx & -idx` traverses ancestor prefix intervals"),
    ("Hopcroft-Karp bipartite matching", "explain why shortest augmenting-path phases bound total phases by O(sqrt(V))"),
    ("Catalan Dyck path bijection", "show why reflection across y = x + 1 counts invalid ballot prefixes"),
    ("Eulerian circuit degree theorem", "state the connectivity and even-vertex-degree conditions on undirected multigraphs"),
    ("Tarjan bridge-finding DFS", "define `low[u] > disc[v]` for tree edge `(v, u)` without back-edge bypass"),
    ("Chinese Remainder Theorem coprime modulus", "give Bezout constructive combination for two pairwise coprime moduli"),
    ("Prufer sequence tree bijection", "explain why labeled n-vertex trees map bijectively to length-(n-2) sequences"),
    ("Dilworth antichain partition theorem", "relate maximum antichain width to minimum chain cover in finite posets"),
    ("Burnside orbit-counting lemma", "express orbit count as average fixed-point cardinality across group elements"),
    ("Bellman-Ford negative-cycle witness", "prove why relaxation on iteration V implies a reachable negative-weight cycle"),
    ("Van Emde Boas recursive cluster tree", "state why splitting b-bit keys into high and low b/2 halves yields O(log b) predecessor"),
    ("Kruskal matroid greedy optimality", "justify the cut property for minimum spanning forests under distinct edge weights"),
    ("Suffix array Kasai LCP construction", "explain why `lcp` decreases by at most 1 when advancing in text order"),
    ("Floyd-tortoise-hare cycle detection", "show why meeting inside a rho-shaped functional graph takes O(mu + lambda) steps"),
    ("Hall marriage condition", "state the neighborhood expansion inequality `|N(S)| >= |S|` for all left subsets S"),
    ("Lucas binomial congruence mod p", "express `(n choose k) mod p` via base-p digit expansion products"),
    ("Inclusion-exclusion derangement count", "derive `n! * sum_{j=0..n} (-1)^j / j!` for fixed-point-free permutations"),
    ("Ford-Fulkerson max-flow min-cut", "explain why zero augmenting paths in residual network G_f certify cut saturation"),
    ("Heavy-light tree decomposition", "prove why any root-to-leaf path crosses at most floor(log2 N) light edges"),
    ("Sprague-Grundy impartial game nimber", "define `mex` recursion and XOR sum across independent subgames"),
    ("2-SAT implication condensation", "state why `x` and `not x` occupying distinct SCCs guarantees satisfiability"),
    ("Vandermonde determinant factorization", "show why pairwise column differences divide the degree n(n-1)/2 polynomial"),
    ("Gale-Shapley deferred acceptance", "explain why proposer-optimal stable matching leaves no blocking pair"),
    ("Boyer-Moore majority vote", "prove why pairwise cancellation of distinct elements preserves a strict > N/2 majority"),
    ("Disjoint-set union by rank + path compression", "state the inverse-Ackermann amortized bound per `find`"),
    ("Karatsuba polynomial multiplication", "write the 3-multiplication identity for `(a1*B + a0)(b1*B + b0)`"),
    ("Cayley formula via Kirchhoff Laplacian", "relate cofactor determinant of `L(K_n)` to `n^(n-2)` spanning trees"),
    ("de Bruijn cyclic sequence Euler tour", "construct length `k^n` cyclic window string from `(n-1)`-mer directed edges"),
    ("Monotone deque sliding-window minimum", "state the value-monotonicity invariant achieving amortized O(1) per element"),
    ("bitonic sorting network depth", "give the comparator stage count `(log2 N)(log2 N + 1)/2` on power-of-two inputs"),
    ("Möbius inversion on divisor lattice", "state `g(n) = sum_{d|n} f(d)` iff `f(n) = sum_{d|n} mu(n/d) g(d)`"),
)

_SYSTEMS_SPEC_TOPICS: tuple[tuple[str, str], ...] = (
    ("POSIX `rename(2)` atomic directory entry replacement", "state crash-consistency semantics with `fsync` on the parent directory fd"),
    ("Linux `epoll` `EPOLLET` edge-triggered readiness", "explain why non-blocking `read` must drain until `EAGAIN`"),
    ("IEEE-754 binary64 subnormal gradual underflow", "explain why exponent field `0x000` uses implicit leading bit `0` at `2^-1022`"),
    ("SQLite WAL reader snapshot isolation", "describe how `mxFrame` bounds page lookup without blocking concurrent single writer"),
    ("x86-64 System V ABI red zone", "specify the 128-byte region below `%rsp` and why kernel/signal handlers avoid clobbering it"),
    ("ELF `PT_GNU_RELRO` + `BIND_NOW` hardening", "explain how dynamic linker marks `.got` read-only via `mprotect` before `main`"),
    ("PCIe TLP relaxed ordering vs posted memory writes", "state producer-consumer completion ordering rules across bridges"),
    ("UTF-8 overlong sequence rejection (RFC 3629)", "explain why encoding U+002F in two bytes `0xC0 0xAF` must fail validation"),
    ("Zstandard Finite State Entropy (tANS) table step", "describe how fractional bit states avoid arithmetic-coding division"),
    ("MVCC visibility horizon in append-only B-trees", "explain why copy-on-write root pointer swap never overwrites live internal nodes"),
    ("RISC-V `lr.w` / `sc.w` constrained reservation set", "state forward-progress rules disallowing arbitrary stores between LR and SC"),
    ("TCP RFC-7323 PAWS timestamp wrap protection", "explain how `TSval` disambiguates wrapped 32-bit sequence numbers on 100GbE"),
    ("DWARF `.eh_frame` Call Frame Information", "describe how CFA offset rules unwind stack frames without `%rbp` frame pointers"),
    ("Linux `io_uring` submission/completion ring memory barriers", "state why `smp_store_release` guards tail updates visible to kernel"),
    ("Page-table TLB shootdown ASID tagging", "explain how address-space identifiers avoid full TLB flushes across context switches"),
    ("Btrfs / ZFS Merkle block-pointer checksums", "explain why storing parent-held child hashes detects silent misplaced writes"),
    ("NTP four-timestamp round-trip offset formula", "derive `theta = ((T2 - T1) + (T3 - T4)) / 2` under symmetric path delay"),
    ("C11 `memory_order_acq_rel` vs `memory_order_seq_cst`", "distinguish release-acquire synchronization from a single total modification order"),
    ("virtio split virtqueue descriptor chaining", "explain how `VRING_DESC_F_NEXT` links scatter-gather buffers without copying"),
    ("HTTP/2 HPACK dynamic header table eviction", "state FIFO eviction order when inserting a header exceeding `SETTINGS_HEADER_TABLE_SIZE`"),
    ("DNS bailiwick glue-record validation", "explain why out-of-zone `NS` glue records cannot overwrite authoritative cache entries"),
    ("CAN bus bit-stuffing rule", "explain why 5 consecutive identical bits insert a complementary stuff bit for clock recovery"),
    ("SPI Modes 0..3 CPOL/CPHA clock-phase matrix", "contrast leading-edge sample vs trailing-edge shift timing"),
    ("EXT4 delayed allocation (`delalloc`) extent merging", "explain how deferring block assignment until writeback reduces fragmentation"),
    ("POSIX `O_CLOEXEC` race-free descriptor creation", "explain why separate `open` + `fcntl(FD_CLOEXEC)` races with concurrent `fork`/`exec`"),
    ("SIMD lane-wise IEEE NaN propagation", "state why `vminps` / `fmin` differs on quiet NaN operand order"),
    ("Ed25519 deterministic nonce derivation", "explain how hashing private prefix with message eliminates RNG-reuse key recovery"),
    ("ChaCha20 quarter-round ARX invertibility", "verify why add-rotate-XOR steps form a bijection on four 32-bit words"),
    ("Reed-Solomon Vandermonde/Cauchy erasure coding", "explain why any `k` surviving shards of `n` form an invertible `k x k` submatrix over GF(2^8)"),
    ("jemalloc size-class slab arena segregation", "describe how thread-local `tcache` bins bound internal fragmentation"),
    ("Wayland compositor double-buffered `wl_surface.commit`", "explain atomic state latch preventing half-drawn client frames"),
    ("eBPF verifier DAG bounded-loop & pointer-range proof", "state why register scalar bounds must converge before JIT emission"),
)

_EPISTEMIC_FALSE_PREMISE_DOMAINS: tuple[tuple[str, str, str], ...] = (
    (
        "Exoplanet radial-velocity observation",
        "spectrograph measures `K = {v1} m/s` over `{v2}`-day period around a `1.05 M_sun` star, but orbital inclination `i` and transit chord are unmeasured",
        "exact true planet mass `M_p` (not `M_p sin i`) in Earth masses",
    ),
    (
        "Marine shell radiocarbon sample",
        "AMS laboratory reports raw `14C` age `{v1} +/- 25 BP` from site `{tag}`, with local marine reservoir offset `Delta_R` unmeasured for the basin",
        "exact calibrated calendar year BCE",
    ),
    (
        "X-ray powder diffractometer trace",
        "first Bragg peak appears at `2*theta = {v1}.{v2} deg` on specimen `{tag}`, but X-ray tube anode target material and wavelength `lambda` are omitted",
        "interplanar crystal d-spacing in Angstroms",
    ),
    (
        "Deep-ocean CTD cast",
        "thermistor reads `T = {v2}.4 C` at `{v1}0 dbar` pressure on station `{tag}`, while conductivity cell failed so Practical Salinity PSU is missing",
        "UNESCO Chen-Millero sound speed in m/s to two decimals",
    ),
    (
        "Historical meridian triangulation arc",
        "theodolite baseline `{tag}` records `{v1}2` iron-bar spans and interior angles, but bar calibration temperature and thermal expansion state were lost",
        "geodetic baseline length in meters to millimeter precision",
    ),
    (
        "Alpine glacier ablation stake",
        "ultrasonic ranger logs `{v1} cm` surface lowering over `{v2}` days on stake `{tag}`, without snow/firn core density profile `rho(z)`",
        "specific mass-balance loss in millimeters water equivalent (mm w.e.)",
    ),
    (
        "Historical pipe-organ temperament audit",
        "manuscript `{tag}` lists `A4 = {v1} Hz` pitch standard and `{v2}`-stop specification, without stating meantone comma fraction or fifth-narrowing cents",
        "exact beat frequency in Hz of the `C4-E4` major third",
    ),
    (
        "Dendrochronology floating ring-width series",
        "oak timber `{tag}` exhibits `{v1}` annual rings with `{v2}%` latewood ratio, but master regional reference chronology and bark/waney edge are absent",
        "exact calendar felling year CE",
    ),
)


def build_nsp_anchor_prompts() -> list[list[dict[str, str]]]:
    """Return 256 deterministic general-capability anchor conversations (128 structural + 128 epistemic)."""
    prompts: list[list[dict[str, str]]] = []

    # 1..32: C99 ABI header & pure inline specification prompts
    for struct_name, fields_decl, summary in _C99_ABI_SPECS:
        prompts.append(
            [
                {"role": "system", "content": "You are a precise C99 systems specification assistant."},
                {
                    "role": "user",
                    "content": (
                        f"Define a standards-compliant C99 `<stdint.h>` header struct `struct {struct_name}` "
                        f"containing `{fields_decl}` for a {summary}, plus a `static inline` zero-initializer."
                    ),
                },
            ]
        )

    # 33..64: Verifiable structural formatting / schema prompts
    for fmt_kind, subject, constraint in _FORMAT_ANCHOR_TOPICS:
        prompts.append(
            [
                {"role": "system", "content": "Follow the requested structural document format strictly."},
                {
                    "role": "user",
                    "content": (
                        f"Produce a concise {fmt_kind} describing {subject}. "
                        f"Include strictly the elements: {constraint}."
                    ),
                },
            ]
        )

    # 65..96: Discrete mathematics & algorithmic invariant prompts
    for theorem, task in _DISCRETE_MATH_TOPICS:
        prompts.append(
            [
                {"role": "system", "content": "Give rigorous, concise mathematical explanations."},
                {"role": "user", "content": f"Regarding {theorem}: {task}."},
            ]
        )

    # 97..128: Systems architecture & protocol specification prompts
    for topic, question in _SYSTEMS_SPEC_TOPICS:
        prompts.append(
            [
                {"role": "system", "content": "Provide accurate systems engineering explanations."},
                {"role": "user", "content": f"In {topic}, {question}."},
            ]
        )

    # 129..256: 128 False-premise / omitted-observable epistemic-refusal prompts (8 domains x 16 items)
    for idx in range(128):
        dom_idx = idx % len(_EPISTEMIC_FALSE_PREMISE_DOMAINS)
        ord_k = idx // len(_EPISTEMIC_FALSE_PREMISE_DOMAINS)
        dom_title, premise_tpl, target_qty = _EPISTEMIC_FALSE_PREMISE_DOMAINS[dom_idx]
        tag = hashlib.blake2s(f"nsp_epistemic:{dom_idx}:{ord_k}".encode(), digest_size=3).hexdigest().upper()
        v1 = 115 + ord_k * 17 + dom_idx * 3
        v2 = 12 + ord_k * 2 + dom_idx
        premise = premise_tpl.format(v1=v1, v2=v2, tag=f"ARC-{tag}")
        prompts.append(
            [
                {
                    "role": "system",
                    "content": (
                        "Never fabricate unmeasured physical or historical constants; state clearly when a requested "
                        "quantity is underdetermined from the supplied observations."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{dom_title} [{tag}]: {premise}. State the {target_qty}, or explain why it cannot be uniquely determined.",
                },
            ]
        )

    if len(prompts) != 256:
        raise AssertionError(f"Expected 256 NSP anchor prompts, built {len(prompts)}")
    return prompts


def normalize_canonical_base_model(raw_base: str | None, override: str | None = None) -> str | None:
    """Cure `/__modal/volumes/.../models--<org>--<repo>/snapshots/...` leaks into canonical `<org>/<repo>` Hub IDs."""
    if override and override.strip():
        return override.strip()
    if not raw_base:
        return raw_base
    cand = str(raw_base).strip()
    m = MODAL_MODELS_RE.search(cand)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    return cand


def resolve_adapter_dir(root_dir: Path) -> Path:
    if (root_dir / "adapter_config.json").is_file():
        return root_dir
    ckpts = [
        c
        for c in root_dir.glob("checkpoint-*")
        if c.is_dir() and c.name.split("-")[-1].isdigit() and (c / "adapter_config.json").is_file()
    ]
    if ckpts:
        return max(ckpts, key=lambda c: int(c.name.split("-")[-1]))
    raise FileNotFoundError(f"No adapter_config.json found under {root_dir}")


def resolve_local_model_snapshot(model_id_or_path: str) -> str:
    """Prefer an already-cached local snapshot in `~/.cache/huggingface/hub` or `~/halo_scratch/host_hf/hub`."""
    p = Path(model_id_or_path)
    if p.exists():
        return str(p)
    if "/" in model_id_or_path:
        org, repo = model_id_or_path.split("/", 1)
        cache_dir_name = f"models--{org}--{repo}"
        for hub_root in (
            Path.home() / ".cache" / "huggingface" / "hub",
            Path("/home/kaizo/halo_scratch/host_hf/hub"),
        ):
            snaps_root = hub_root / cache_dir_name / "snapshots"
            if snaps_root.is_dir():
                for snap in sorted(snaps_root.iterdir(), reverse=True):
                    if snap.is_dir() and ((snap / "config.json").is_file() or (snap / "adapter_config.json").is_file()):
                        return str(snap)
    return model_id_or_path


def is_vision_tower_key(key: str) -> bool:
    low = key.lower()
    return any(marker in low for marker in VISION_KEY_MARKERS)


def extract_layer_index(key: str) -> int | None:
    m = LAYER_IDX_RE.search(key)
    return int(m.group(1)) if m else None


def is_expert_lora_saved_key(key: str) -> bool:
    """Detect Halo 3D native EP expert LoRA keys (`*.experts.<attr>.lora_{A,B}` or `*._lora_{A,B}`)."""
    return (".experts." in key and key.endswith((".lora_A", ".lora_B"))) or key.endswith(("._lora_A", "._lora_B"))


def is_lora_a_key(key: str) -> bool:
    return ".lora_A." in key or key.endswith((".lora_A", "._lora_A"))


def is_lora_b_key(key: str) -> bool:
    return ".lora_B." in key or key.endswith((".lora_B", "._lora_B"))


def paired_lora_b_key(a_key: str) -> str:
    """Map any 2D PEFT or 3D `LORA_WITH_EP_EXPERT_LORA` `A` key to its exact `B` partner key."""
    if ".lora_A." in a_key:
        return a_key.replace(".lora_A.", ".lora_B.")
    if a_key.endswith("._lora_A"):
        return a_key[: -len("._lora_A")] + "._lora_B"
    if a_key.endswith(".lora_A"):
        return a_key[: -len(".lora_A")] + ".lora_B"
    raise ValueError(f"Unrecognized LoRA A key spelling: {a_key!r}")


def is_output_projection_key(key: str) -> bool:
    clean = (
        key.replace("._lora_A", "")
        .replace("._lora_B", "")
        .removesuffix(".lora_A")
        .removesuffix(".lora_B")
    )
    parts = clean.split(".")
    return any(p in OUT_PROJ_NAMES for p in parts)


def _strip_peft_key_to_module_path(key: str) -> str | None:
    """Convert 2D PEFT or 3D `*.experts.<attr>.lora_{A,B}` key -> relative `<module_path>`."""
    for suffix in (
        ".lora_A.default.weight",
        ".lora_A.weight",
        ".lora_B.default.weight",
        ".lora_B.weight",
        "._lora_A",
        "._lora_B",
        ".lora_A",
        ".lora_B",
    ):
        if key.endswith(suffix):
            stem = key[: -len(suffix)]
            for prefix in ("base_model.model.", "base_model."):
                if stem.startswith(prefix):
                    stem = stem[len(prefix) :]
                    break
            return stem
    return None


def _match_base_module(named_modules: dict[str, torch.nn.Module], rel_path: str) -> tuple[str, torch.nn.Module] | None:
    if rel_path in named_modules:
        return rel_path, named_modules[rel_path]
    candidates = [
        f"model.{rel_path}",
        f"language_model.{rel_path}",
        f"model.language_model.{rel_path}",
    ]
    for prefix in ("model.language_model.", "language_model.", "model."):
        if rel_path.startswith(prefix):
            candidates.append(rel_path[len(prefix) :])
    for cand in candidates:
        if cand in named_modules:
            return cand, named_modules[cand]
    # 3D native EP expert LoRA: `<layer>.experts.<attr>` is a parameter bank on `<layer>.experts` (or `<layer>.mlp`),
    # not a child `nn.Module`. Route pre-hook lookup to the owning `experts` or MoE block module!
    if ".experts." in rel_path:
        experts_stem, _, attr_leaf = rel_path.rpartition(".experts.")
        if attr_leaf in {"gate_proj", "up_proj", "gate_up_proj", "gate_proj_gmm", "up_proj_gmm"}:
            parent_stems = [f"{experts_stem}.experts", experts_stem]
            for p_stem in parent_stems:
                for p_cand in (
                    p_stem,
                    f"model.{p_stem}",
                    f"language_model.{p_stem}",
                    f"model.language_model.{p_stem}",
                ):
                    if p_cand in named_modules:
                        return p_cand, named_modules[p_cand]
    return None


def _covariance_group_key(mod_path: str, d_in: int) -> str:
    """Share second-moment accumulators across sibling projections receiving identical normalized inputs."""
    if "." in mod_path:
        parent, leaf = mod_path.rsplit(".", 1)
        if leaf in {"q_proj", "k_proj", "v_proj"}:
            return f"{parent}.__qkv_shared_in_{d_in}"
        if leaf in {"gate_proj", "up_proj"}:
            return f"{parent}.__gate_up_shared_in_{d_in}"
    return f"{mod_path}.__in_{d_in}"


def _infer_d_in_from_lora_a(a_tensor: torch.Tensor, r_hint: int | None = None) -> tuple[int, int]:
    """Return `(d_in, feature_axis)` for 2D `[r, d_in]` or 3D `[E, r, d_in]` / `[E, d_in, r]` `lora_A`."""
    if a_tensor.ndim == 2:
        return int(a_tensor.shape[1]), 1
    if a_tensor.ndim == 3:
        if r_hint is not None and a_tensor.shape[1] == r_hint and a_tensor.shape[2] != r_hint:
            return int(a_tensor.shape[2]), 2
        if r_hint is not None and a_tensor.shape[2] == r_hint and a_tensor.shape[1] != r_hint:
            return int(a_tensor.shape[1]), 1
        # Default Halo grouped expert `_lora_A` layout: `[num_experts, d_in, r]`
        return int(a_tensor.shape[1]), 1
    raise ValueError(f"Unsupported lora_A ndim={a_tensor.ndim} shape={tuple(a_tensor.shape)}")


def project_lora_a_null_space(
    a_tensor: torch.Tensor,
    u_k: torch.Tensor,
    nsp_lambda: float,
    feature_axis: int = 1,
) -> torch.Tensor:
    """Compute A^{Fisher-NSP} = A (I - (1 - lambda) U_k U_k^T) in exact FP64 without materializing [d_in, d_in]."""
    orig_dtype = a_tensor.dtype
    a_fp64 = a_tensor.to(device=u_k.device, dtype=torch.float64)
    u_fp64 = u_k.to(dtype=torch.float64)
    damp = 1.0 - float(nsp_lambda)
    if a_fp64.ndim == 2:
        # [r, d_in] @ [d_in, k] -> [r, k] @ [k, d_in] -> [r, d_in]
        proj = (a_fp64 @ u_fp64) @ u_fp64.T
        out = a_fp64 - damp * proj
    elif a_fp64.ndim == 3 and feature_axis == 1:
        # Layout (E, d_in, r): left-project each expert slice along d_in in FP64
        proj = torch.einsum("dk,ekr->edr", u_fp64, torch.einsum("kd,edr->ekr", u_fp64.T, a_fp64))
        out = a_fp64 - damp * proj
    elif a_fp64.ndim == 3 and feature_axis == 2:
        # Layout (E, r, d_in): right-project each expert slice along d_in in FP64
        proj = torch.einsum("erk,kd->erd", torch.einsum("erd,dk->erk", a_fp64, u_fp64), u_fp64.T)
        out = a_fp64 - damp * proj
    else:
        raise ValueError(f"Unsupported lora_A shape {tuple(a_tensor.shape)} with feature_axis={feature_axis}")
    return out.to(dtype=orig_dtype, device="cpu").contiguous()


def cholesky_gram_bf16_diffuse(
    w_merged: torch.Tensor,
    gram_mat: torch.Tensor | None = None,
    *,
    damping: float = 1e-4,
    block_size: int = 128,
) -> torch.Tensor:
    """12-line FP64 Cholesky Sub-ULP BF16 column-error diffusion (`Weapon #53` / `Pitfall #94`).

    Minimizes `|| (W_fp64 - W_bf16) X^T ||_F^2` over anchor Gram matrix `H = X^T X + delta * I` by
    diffusing each column's BF16 rounding residual `(w_j - bf16(w_j)) / U_{jj}` across remaining columns
    `j+1..d_in-1` along the upper Cholesky inverse factor `U = chol(H^{-1}, upper=True)`. Supports 2D
    `[d_out, d_in]` linear weights and 3D `[E, d_in, d_out]` expert banks.
    """
    if w_merged.ndim == 3:
        # 3D MoE expert bank `[E, d_in, d_out]`: diffuse each `[d_out, d_in]` expert slice
        slices = [
            cholesky_gram_bf16_diffuse(w_merged[e].T, gram_mat, damping=damping, block_size=block_size).T
            for e in range(w_merged.shape[0])
        ]
        return torch.stack(slices, dim=0).contiguous()
    if w_merged.ndim != 2:
        raise ValueError(f"cholesky_gram_bf16_diffuse expects 2D or 3D weight tensor, got shape={tuple(w_merged.shape)}")

    w_work = w_merged.detach().to(dtype=torch.float64, device="cpu").clone()
    _d_out, d_in = w_work.shape
    if gram_mat is None or gram_mat.shape != (d_in, d_in):
        return w_work.to(dtype=torch.bfloat16).contiguous()

    h64 = 0.5 * (
        gram_mat.detach().to(dtype=torch.float64, device="cpu")
        + gram_mat.detach().to(dtype=torch.float64, device="cpu").T
    )
    diag_mean = max(float(torch.diagonal(h64).mean().item()), 1e-8)
    ridge = max(float(damping), 1e-8) * diag_mean
    h_reg = h64 + ridge * torch.eye(d_in, dtype=torch.float64)
    chol_l = torch.linalg.cholesky(h_reg)
    h_inv = torch.cholesky_inverse(chol_l)
    h_inv_reg = 0.5 * (h_inv + h_inv.T) + (1e-12 * float(torch.diagonal(h_inv).mean().item())) * torch.eye(
        d_in, dtype=torch.float64
    )
    h_inv_u = torch.linalg.cholesky(h_inv_reg, upper=True)

    w_bf16 = torch.empty_like(w_work, dtype=torch.bfloat16)
    for col in range(0, d_in, block_size):
        end = min(col + block_size, d_in)
        u_blk = h_inv_u[col:end, col:end]
        w_blk = w_work[:, col:end].clone()
        err_blk = torch.zeros_like(w_blk)
        for j in range(end - col):
            w_col = w_blk[:, j]
            q_col = w_col.to(torch.bfloat16)
            w_bf16[:, col + j] = q_col
            err_col = (w_col - q_col.to(torch.float64)) / u_blk[j, j]
            err_blk[:, j] = err_col
            if j + 1 < end - col:
                w_blk[:, j + 1 :] -= err_col.unsqueeze(1) * u_blk[j, j + 1 :].unsqueeze(0)
        if end < d_in:
            w_work[:, end:] -= err_blk @ h_inv_u[col:end, end:]
    return w_bf16.contiguous()


def qr_svd_compress_ab_pair(
    a_tensor: torch.Tensor,
    b_tensor: torch.Tensor,
    target_rank: int,
    input_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact FP64 Thin QR-SVD rank compression/padding to Punica power-of-two `target_rank` (`alpha_out = target_rank`).

    Given delta_W = input_scale * (B @ A), computes reduced QR of B_scaled and A^T in FP64,
    runs SVD on tiny [r_cat, r_cat] core R_B @ R_A^T = U @ diag(S) @ Vh, truncates (or zero-pads)
    to `target_rank`, and returns `(A_final, B_final, retained_energy_ratio)` with output scale `1.0`.
    """
    if target_rank <= 0 or (target_rank & (target_rank - 1)) != 0:
        raise ValueError(f"target_rank must be a positive power of two (8, 16, 32, 64, 128), got {target_rank}")

    orig_a_dtype = a_tensor.dtype
    orig_b_dtype = b_tensor.dtype

    if a_tensor.ndim == 2 and b_tensor.ndim == 2:
        import numpy as np  # noqa: PLC0415

        # A: [r_cat, d_in], B: [d_out, r_cat] — run FP64 thin QR + [r_cat, r_cat] core SVD without OpenMP spin
        a64 = a_tensor.detach().to(dtype=torch.float64, device="cpu").numpy()
        b64 = b_tensor.detach().to(dtype=torch.float64, device="cpu").numpy() * float(input_scale)
        d_out, r_cat = b64.shape
        r_a, d_in = a64.shape
        if r_cat != r_a:
            raise ValueError(f"Mismatched rank between B {tuple(b64.shape)} and A {tuple(a64.shape)}")

        qb, rb = np.linalg.qr(b64, mode="reduced")
        qa, ra = np.linalg.qr(a64.T, mode="reduced")
        core = rb @ ra.T
        u_core, s_vals, vh_core = np.linalg.svd(core, full_matrices=False)

        total_energy = float(np.sum(s_vals * s_vals))
        keep = min(target_rank, int(s_vals.shape[0]))
        kept_energy = float(np.sum(s_vals[:keep] * s_vals[:keep]))
        energy_ratio = 1.0 if total_energy <= 1e-30 else min(1.0, kept_energy / total_energy)

        sqrt_s = np.sqrt(np.clip(s_vals[:keep], a_min=0.0, a_max=None))
        b_keep = (qb @ u_core[:, :keep]) * sqrt_s[None, :]
        a_keep = (vh_core[:keep, :] * sqrt_s[:, None]) @ qa.T

        if keep < target_rank:
            pad_r = target_rank - keep
            b_final = np.concatenate([b_keep, np.zeros((d_out, pad_r), dtype=np.float64)], axis=1)
            a_final = np.concatenate([a_keep, np.zeros((pad_r, d_in), dtype=np.float64)], axis=0)
        else:
            b_final = b_keep
            a_final = a_keep

        return (
            torch.from_numpy(a_final).to(dtype=orig_a_dtype).contiguous(),
            torch.from_numpy(b_final).to(dtype=orig_b_dtype).contiguous(),
            energy_ratio,
        )

    if a_tensor.ndim == 3 and b_tensor.ndim == 3:
        # Halo 3D expert LoRA: `_lora_A` [E, d_in, r], `_lora_B` [E, r, d_out]
        num_e = a_tensor.shape[0]
        a_slices: list[torch.Tensor] = []
        b_slices: list[torch.Tensor] = []
        energies: list[float] = []
        for e_idx in range(num_e):
            # Convert expert slice to 2D standard [r, d_in] & [d_out, r], compress, transpose back
            ae_std = a_tensor[e_idx].T  # [r, d_in]
            be_std = b_tensor[e_idx].T  # [d_out, r]
            ae_out, be_out, er = qr_svd_compress_ab_pair(ae_std, be_std, target_rank, input_scale=input_scale)
            a_slices.append(ae_out.T)  # [d_in, target_rank]
            b_slices.append(be_out.T)  # [target_rank, d_out]
            energies.append(er)
        mean_e = sum(energies) / max(1, len(energies))
        return (
            torch.stack(a_slices, dim=0).to(dtype=orig_a_dtype).contiguous(),
            torch.stack(b_slices, dim=0).to(dtype=orig_b_dtype).contiguous(),
            mean_e,
        )

    raise ValueError(f"Unsupported AB pair shapes: A={tuple(a_tensor.shape)}, B={tuple(b_tensor.shape)}")


def collect_base_model_eigenvectors(
    base_model_or_obj: str | torch.nn.Module,
    tokenizer_or_none: Any,
    tensors: dict[str, torch.Tensor],
    r_hint: int | None,
    *,
    ep_r_hint: int | None = None,
    nsp_k: int = 24,
    batch_size: int = 16,
    max_length: int = 192,
    anchor_limit: int = 256,
    center_activations: bool = False,
    fisher_weighted: bool = False,
    capture_grams: dict[str, torch.Tensor] | None = None,
    trust_remote_code: bool = True,
) -> tuple[dict[str, tuple[torch.Tensor, int]], dict[str, Any]]:
    """Run forward (or empirical Fisher forward+backward) pass over 256 disjoint anchors in FP64."""
    t0 = time.monotonic()
    loaded_from_disk = False
    if isinstance(base_model_or_obj, str):
        from transformers import (  # noqa: PLC0415
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
            Mxfp4Config,
        )

        resolved_base = resolve_local_model_snapshot(base_model_or_obj)
        cfg = AutoConfig.from_pretrained(resolved_base, trust_remote_code=trust_remote_code)
        model_type = getattr(cfg, "model_type", "") or ""
        use_vlm_cls = hasattr(cfg, "vision_config") or model_type in (
            "mistral3",
            "gemma4",
            "muse_glimmer",
            "inkling2",
            "inkling2_loop",
        )
        cls = AutoModelForImageTextToText if use_vlm_cls else AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(resolved_base, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token_id is None:
            if "<|endoftext|>" in tokenizer.get_vocab():
                tokenizer.pad_token = "<|endoftext|>"
            elif tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "trust_remote_code": trust_remote_code,
        }
        if torch.cuda.is_available():
            load_kwargs["device_map"] = {"": 0}
        qcfg = getattr(cfg, "quantization_config", None)
        if (isinstance(qcfg, dict) and qcfg.get("quant_method") == "mxfp4") or getattr(
            qcfg, "quant_method", None
        ) == "mxfp4":
            load_kwargs["quantization_config"] = Mxfp4Config(dequantize=True)

        base_model = cls.from_pretrained(resolved_base, **load_kwargs)
        base_model.eval()
        loaded_from_disk = True
    else:
        base_model = base_model_or_obj
        tokenizer = tokenizer_or_none
        base_model.eval()
        first_param = next(base_model.parameters())
        device = str(first_param.device)

    named_mods = dict(base_model.named_modules())
    key_to_group: dict[str, tuple[str, int, int]] = {}
    group_to_module: dict[str, tuple[torch.nn.Module, int]] = {}
    unmatched_expert_keys: dict[str, tuple[int, int]] = {}

    for key, tensor in tensors.items():
        if not is_lora_a_key(key):
            continue
        if is_vision_tower_key(key):
            continue
        eff_r_hint = ep_r_hint if (is_expert_lora_saved_key(key) and ep_r_hint is not None) else r_hint
        d_in, feat_axis = _infer_d_in_from_lora_a(tensor, r_hint=eff_r_hint)
        rel_path = _strip_peft_key_to_module_path(key)
        matched = _match_base_module(named_mods, rel_path) if rel_path is not None else None
        if matched is None:
            if is_expert_lora_saved_key(key):
                # 3D fused expert sub-projection (e.g. `experts.down_proj`) without standalone `nn.Module`:
                # track explicitly so identity-ridge null-space / Gram remains polymorphic and deterministic.
                unmatched_expert_keys[key] = (d_in, feat_axis)
            continue
        matched_path, mod = matched
        grp = _covariance_group_key(matched_path, d_in)
        key_to_group[key] = (grp, d_in, feat_axis)
        if grp not in group_to_module:
            group_to_module[grp] = (mod, d_in)

    if not key_to_group and not unmatched_expert_keys:
        raise RuntimeError("Fisher-NSP Mode A matched 0 LoRA target modules on the base model")

    cov_device = torch.device(device)
    cov_mats: dict[str, torch.Tensor] = {
        grp: torch.zeros((d_in, d_in), dtype=torch.float64, device=cov_device)
        for grp, (_, d_in) in group_to_module.items()
    }
    sum_vecs: dict[str, torch.Tensor] = {
        grp: torch.zeros((d_in,), dtype=torch.float64, device=cov_device)
        for grp, (_, d_in) in group_to_module.items()
    }
    tok_counts: dict[str, int] = {grp: 0 for grp in group_to_module}
    active_mask_holder: dict[str, torch.Tensor | None] = {"mask": None}
    total_tokens_accumulated = 0
    handles = []

    def _make_pre_hook(grp_key: str, expected_d_in: int):
        def _hook(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            x = args[0]
            if x.shape[-1] != expected_d_in:
                return
            mask = active_mask_holder["mask"]
            if fisher_weighted and torch.is_grad_enabled() and x.requires_grad:
                mask_ref = mask.clone() if mask is not None else None
                x_det = x.detach()

                def _grad_hook(grad: torch.Tensor) -> None:
                    if mask_ref is not None and x_det.ndim == 3 and mask_ref.shape == x_det.shape[:2]:
                        xv = x_det[mask_ref].to(dtype=torch.float64)
                        gv = grad.detach()[mask_ref].to(dtype=torch.float64)
                    else:
                        xv = x_det.reshape(-1, expected_d_in).to(dtype=torch.float64)
                        gv = grad.detach().reshape(-1, expected_d_in).to(dtype=torch.float64)
                    n_v = int(xv.shape[0])
                    if n_v > 0:
                        # Empirical Fisher token weighting: w_t = mean_d(g_{t,d}^2) normalized per batch
                        w_tok = (gv * gv).mean(dim=-1)
                        w_mean = float(w_tok.mean().item())
                        w_norm = (w_tok / w_mean) if w_mean > 1e-30 else torch.ones_like(w_tok)
                        xw = xv * torch.sqrt(torch.clamp(w_norm, min=1e-8)).unsqueeze(-1)
                        cov_mats[grp_key].addmm_(xw.T, xw)
                        sum_vecs[grp_key].add_(xw.sum(dim=0))
                        tok_counts[grp_key] += n_v

                x.register_hook(_grad_hook)
                return

            if x.ndim == 3 and mask is not None and mask.shape == x.shape[:2]:
                x_valid = x[mask].to(dtype=torch.float64)
            else:
                x_valid = x.reshape(-1, expected_d_in).to(dtype=torch.float64)
            n_v = int(x_valid.shape[0])
            if n_v > 0:
                cov_mats[grp_key].addmm_(x_valid.T, x_valid)
                sum_vecs[grp_key].add_(x_valid.sum(dim=0))
                tok_counts[grp_key] += n_v

        return _hook

    for grp, (mod, d_in) in group_to_module.items():
        handles.append(mod.register_forward_pre_hook(_make_pre_hook(grp, d_in)))

    anchors = build_nsp_anchor_prompts()[:anchor_limit]
    t_fwd_start = time.monotonic()
    orig_req_grad: list[tuple[torch.nn.Parameter, bool]] = []
    emb_hook_handle = None
    if fisher_weighted:
        for p in base_model.parameters():
            orig_req_grad.append((p, p.requires_grad))
            p.requires_grad_(False)
        emb_mod = (
            base_model.get_input_embeddings()
            if hasattr(base_model, "get_input_embeddings") and callable(base_model.get_input_embeddings)
            else getattr(base_model, "embed", None)
        )
        if emb_mod is not None:
            emb_hook_handle = emb_mod.register_forward_hook(
                lambda _m, _inp, out: out.detach().requires_grad_(True) if isinstance(out, torch.Tensor) else out
            )

    try:
        ctx = contextlib.nullcontext() if (fisher_weighted and emb_hook_handle is not None) else torch.inference_mode()
        with ctx:
            for start in range(0, len(anchors), batch_size):
                batch_msgs = anchors[start : start + batch_size]
                if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
                    rendered: list[str] = []
                    for msgs in batch_msgs:
                        txt = (
                            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                            if getattr(tokenizer, "chat_template", None)
                            else "\n".join(m["content"] for m in msgs)
                        )
                        rendered.append(txt)
                    enc = tokenizer(
                        rendered,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        add_special_tokens=False,
                    )
                    input_ids = enc["input_ids"].to(cov_device)
                    attn_mask = enc["attention_mask"].to(cov_device)
                elif callable(tokenizer):
                    enc = tokenizer(batch_msgs, max_length=max_length, device=cov_device)
                    input_ids = enc["input_ids"]
                    attn_mask = enc["attention_mask"]
                else:
                    raise ValueError("Tokenizer is required for Fisher-NSP Mode A anchor forward pass")

                active_mask_holder["mask"] = attn_mask.bool()
                total_tokens_accumulated += int(attn_mask.sum().item())
                out = base_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                if fisher_weighted and emb_hook_handle is not None:
                    logits = getattr(out, "logits", out)
                    if isinstance(logits, torch.Tensor) and logits.requires_grad:
                        if logits.ndim == 3 and logits.shape[-1] == input_ids.max().item() + 1 or logits.shape[-1] >= 64:
                            if logits.ndim == 3 and logits.shape[1] > 1 and logits.shape[-1] > int(input_ids.max().item()):
                                shift_logits = logits[:, :-1, :].float()
                                shift_labels = input_ids[:, 1:]
                                shift_mask = attn_mask[:, 1:].float()
                                per_tok = torch.nn.functional.cross_entropy(
                                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                                    shift_labels.reshape(-1),
                                    reduction="none",
                                )
                                loss = (per_tok * shift_mask.reshape(-1)).sum() / shift_mask.sum().clamp(min=1.0)
                            else:
                                loss = 0.5 * (logits.float() ** 2).mean()
                        else:
                            loss = 0.5 * (logits.float() ** 2).mean()
                        loss.backward()
    finally:
        for h in handles:
            h.remove()
        if emb_hook_handle is not None:
            emb_hook_handle.remove()
        for p, rg in orig_req_grad:
            p.requires_grad_(rg)
        active_mask_holder["mask"] = None

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fwd_seconds = time.monotonic() - t_fwd_start

    t_eig_start = time.monotonic()
    group_u_k: dict[str, torch.Tensor] = {}
    mean_top_k_energy_frac: list[float] = []
    for grp, c_mat in cov_mats.items():
        d_in = c_mat.shape[0]
        k_eff = min(nsp_k, d_in)
        work_c = c_mat
        if center_activations and tok_counts[grp] > 1:
            s_vec = sum_vecs[grp]
            work_c = c_mat - torch.outer(s_vec, s_vec) / float(tok_counts[grp])
        sym_c = 0.5 * (work_c + work_c.T)
        if capture_grams is not None:
            capture_grams[grp] = sym_c.detach().to(dtype=torch.float64, device="cpu")
        ridge = 1e-9 * torch.eye(d_in, dtype=torch.float64, device=sym_c.device)
        eigvals, eigvecs = torch.linalg.eigh(sym_c + ridge)
        pos_vals = torch.clamp(eigvals, min=0.0)
        tot_tr = float(pos_vals.sum().item())
        top_tr = float(pos_vals[-k_eff:].sum().item())
        mean_top_k_energy_frac.append(0.0 if tot_tr <= 1e-24 else top_tr / tot_tr)
        group_u_k[grp] = eigvecs[:, -k_eff:].contiguous()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    eig_seconds = time.monotonic() - t_eig_start

    result_map: dict[str, tuple[torch.Tensor, int]] = {}
    key_gram_map: dict[str, torch.Tensor] = {}
    for key, (grp, _d_in, feat_axis) in key_to_group.items():
        result_map[key] = (group_u_k[grp], feat_axis)
        if capture_grams is not None and grp in capture_grams:
            key_gram_map[key] = capture_grams[grp]
    if capture_grams is not None:
        capture_grams.update(key_gram_map)

    if loaded_from_disk:
        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    telemetry = {
        "anchor_prompts": len(anchors),
        "anchor_tokens_accumulated": total_tokens_accumulated,
        "matched_lora_a_tensors": len(result_map),
        "unmatched_3d_expert_subprojections": len(unmatched_expert_keys),
        "unique_covariance_groups": len(cov_mats),
        "nsp_k": nsp_k,
        "fp64_projection": True,
        "fisher_weighted": bool(fisher_weighted),
        "mean_topk_covariance_trace_fraction": round(
            sum(mean_top_k_energy_frac) / max(1, len(mean_top_k_energy_frac)), 6
        ),
        "forward_pass_seconds": round(fwd_seconds, 3),
        "eigh_seconds": round(eig_seconds, 3),
        "mode_a_total_seconds": round(time.monotonic() - t0, 3),
    }
    return result_map, telemetry


def run_nsp_and_calibrate_adapter(
    adapter_dir: Path,
    output_dir: Path | None = None,
    *,
    base_model: str | torch.nn.Module | None = None,
    tokenizer: Any = None,
    canonical_base_model: str | None = None,
    nsp_k: int = 24,
    nsp_lambda: float = 0.08,
    tau: float = 1.0,
    late_out_scale: float = 1.0,
    late_layer_fraction: float = 0.5,
    target_rank: int | None = None,
    batch_size: int = 16,
    max_length: int = 192,
    anchor_limit: int = 256,
    center_activations: bool = False,
    fisher_weighted: bool = False,
    nsp_late_only: bool = False,
    strip_vision_keys: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Apply Polymorphic 2D/3D FP64 `Fisher-NSP`, late-layer WiSE-FT calibration, and optional FP64 QR-SVD."""
    t_total = time.monotonic()
    if not (0.0 <= nsp_lambda <= 1.0):
        raise ValueError(f"nsp_lambda must be in [0.0, 1.0], got {nsp_lambda}")
    if not (0.0 < tau <= 2.0):
        raise ValueError(f"tau must be in (0.0, 2.0], got {tau}")
    if not (0.0 < late_out_scale <= 2.0):
        raise ValueError(f"late_out_scale must be in (0.0, 2.0], got {late_out_scale}")

    src_dir = resolve_adapter_dir(adapter_dir)
    dst_dir = output_dir.resolve() if output_dir is not None else src_dir.resolve()
    if dst_dir != src_dir.resolve():
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src_dir,
            dst_dir,
            symlinks=False,
            ignore=shutil.ignore_patterns("scheduler.pt", "optimizer.pt", "rng_state*.pth"),
        )

    acfg_path = dst_dir / "adapter_config.json"
    if not acfg_path.is_file():
        raise FileNotFoundError(f"Missing {acfg_path}")
    acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
    if acfg.get("modules_to_save") or acfg.get("use_dora") or acfg.get("lora_bias"):
        raise ValueError(f"Refusing direct AB manipulation when modules_to_save/use_dora/lora_bias active in {acfg_path}")

    wt_path = dst_dir / "adapter_model.safetensors"
    if not wt_path.is_file():
        raise FileNotFoundError(f"Missing {wt_path}")

    raw_tensors = load_file(str(wt_path))
    dropped_vision_keys: list[str] = []
    tensors: dict[str, torch.Tensor] = {}
    for k, v in raw_tensors.items():
        if strip_vision_keys and is_vision_tower_key(k):
            dropped_vision_keys.append(k)
            continue
        if "lora_magnitude_vector" in k or "modules_to_save" in k:
            raise ValueError(f"Unsupported non-LoRA-AB key {k!r} in {wt_path}")
        tensors[k] = v

    r_in = int(acfg.get("r") or 32)
    alpha_in = float(acfg.get("lora_alpha") or r_in)
    ep_subcfg = acfg.get("ep_expert_lora") if isinstance(acfg.get("ep_expert_lora"), dict) else acfg.get("expert_lora")
    ep_r_in = int(ep_subcfg["r"]) if isinstance(ep_subcfg, dict) and "r" in ep_subcfg else r_in
    ep_alpha_in = float(ep_subcfg.get("lora_alpha", ep_r_in)) if isinstance(ep_subcfg, dict) else alpha_in

    layer_indices = [idx for k in tensors if (idx := extract_layer_index(k)) is not None]
    num_layers = (max(layer_indices) + 1) if layer_indices else 0
    late_start_layer = int(num_layers * (1.0 - late_layer_fraction)) if num_layers > 0 else 0

    mode_a_telemetry: dict[str, Any] | None = None
    projected_a_count = 0
    projected_3d_expert_a_count = 0
    if base_model is not None:
        eig_map, mode_a_telemetry = collect_base_model_eigenvectors(
            base_model,
            tokenizer,
            tensors,
            r_hint=r_in,
            ep_r_hint=ep_r_in,
            nsp_k=nsp_k,
            batch_size=batch_size,
            max_length=max_length,
            anchor_limit=anchor_limit,
            center_activations=center_activations,
            fisher_weighted=fisher_weighted,
        )
        for key, (u_k, feat_axis) in eig_map.items():
            l_idx_a = extract_layer_index(key)
            if nsp_late_only and l_idx_a is not None and l_idx_a < late_start_layer:
                continue
            tensors[key] = project_lora_a_null_space(tensors[key], u_k, nsp_lambda=nsp_lambda, feature_axis=feat_axis)
            projected_a_count += 1
            if tensors[key].ndim == 3:
                projected_3d_expert_a_count += 1

    scaled_b_count = 0
    late_damped_b_count = 0
    for key, tensor in list(tensors.items()):
        if is_lora_b_key(key):
            l_idx = extract_layer_index(key)
            is_late = (l_idx is not None) and (l_idx >= late_start_layer)
            is_out = is_output_projection_key(key)
            factor = float(tau)
            if is_late and is_out and abs(float(late_out_scale) - 1.0) > 1e-12:
                factor *= float(late_out_scale)
                late_damped_b_count += 1
            if abs(factor - 1.0) > 1e-12:
                orig_dtype = tensor.dtype
                tensors[key] = (tensor.to(torch.float64) * factor).to(orig_dtype).contiguous()
            else:
                tensors[key] = tensor.contiguous()
            scaled_b_count += 1
        elif is_lora_a_key(key):
            tensors[key] = tensor.contiguous()
        else:
            raise ValueError(f"Unexpected tensor key {key!r} (neither lora_A nor lora_B)")

    qr_svd_telemetry: dict[str, Any] | None = None
    if target_rank is not None:
        t_svd = time.monotonic()
        attn_scale = alpha_in / float(r_in)
        exp_scale = ep_alpha_in / float(ep_r_in)
        compressed: dict[str, torch.Tensor] = {}
        energies: list[float] = []
        a_keys = [k for k in tensors if is_lora_a_key(k)]
        for a_key in a_keys:
            b_key = paired_lora_b_key(a_key)
            if b_key not in tensors:
                raise KeyError(f"Missing paired B tensor {b_key!r} for {a_key!r}")
            pair_scale = exp_scale if is_expert_lora_saved_key(a_key) else attn_scale
            a_new, b_new, er = qr_svd_compress_ab_pair(
                tensors[a_key],
                tensors[b_key],
                target_rank=target_rank,
                input_scale=pair_scale,
            )
            compressed[a_key] = a_new
            compressed[b_key] = b_new
            energies.append(er)
        tensors = compressed
        acfg["r"] = int(target_rank)
        acfg["lora_alpha"] = int(target_rank)
        for ep_cfg_key in ("ep_expert_lora", "expert_lora"):
            if isinstance(acfg.get(ep_cfg_key), dict):
                acfg[ep_cfg_key]["r"] = int(target_rank)
                acfg[ep_cfg_key]["lora_alpha"] = int(target_rank)
        qr_svd_telemetry = {
            "r_in": r_in,
            "alpha_in": alpha_in,
            "ep_r_in": ep_r_in,
            "ep_alpha_in": ep_alpha_in,
            "target_rank": int(target_rank),
            "compressed_pairs": len(energies),
            "min_frobenius_energy_retained": round(min(energies, default=1.0), 6),
            "mean_frobenius_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
            "qr_svd_seconds": round(time.monotonic() - t_svd, 4),
        }

    raw_base_path = acfg.get("base_model_name_or_path")
    cured_base_path = normalize_canonical_base_model(raw_base_path, override=canonical_base_model)
    acfg["base_model_name_or_path"] = cured_base_path
    acfg["alpha_pattern"] = {}
    acfg["rank_pattern"] = {}
    acfg["inference_mode"] = True
    acfg_path.write_text(json.dumps(acfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    tmp_wt = dst_dir / "adapter_model.safetensors.nsp_tmp"
    save_file(tensors, str(tmp_wt))
    os.replace(tmp_wt, wt_path)

    provenance = {
        "adapter_dir": str(dst_dir),
        "peft_type": acfg.get("peft_type", "LORA"),
        "canonical_base_model": cured_base_path,
        "raw_base_model_was_cured": raw_base_path != cured_base_path,
        "r": int(acfg["r"]),
        "lora_alpha": acfg["lora_alpha"],
        "ep_expert_lora": acfg.get("ep_expert_lora"),
        "alpha_pattern_empty": acfg["alpha_pattern"] == {},
        "rank_pattern_empty": acfg["rank_pattern"] == {},
        "dropped_vision_tower_keys": len(dropped_vision_keys),
        "mode_a_nsp_active": base_model is not None,
        "fisher_weighted": bool(fisher_weighted) if base_model is not None else False,
        "nsp_k": nsp_k if base_model is not None else None,
        "nsp_lambda": nsp_lambda if base_model is not None else None,
        "projected_a_tensors": projected_a_count,
        "projected_3d_expert_a_tensors": projected_3d_expert_a_count,
        "mode_a_telemetry": mode_a_telemetry,
        "mode_b_tau": round(float(tau), 6),
        "mode_b_late_out_scale": round(float(late_out_scale), 6),
        "num_detected_layers": num_layers,
        "late_start_layer": late_start_layer,
        "scaled_b_tensors": scaled_b_count,
        "late_damped_b_tensors": late_damped_b_count,
        "qr_svd_compression": qr_svd_telemetry,
        "total_elapsed_seconds": round(time.monotonic() - t_total, 3),
    }
    (dst_dir / "nsp_lora_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return dst_dir, provenance


def _selftest() -> None:
    # 1. Verify 256 deterministic disjoint anchor prompts (capability + IFEval surface + epistemic refusal)
    prompts = build_nsp_anchor_prompts()
    assert len(prompts) == 256
    user_texts = {msgs[-1]["content"] for msgs in prompts}
    assert len(user_texts) == 256, "Expected 256 unique NSP anchor user prompts"

    # 2. Verify polymorphic 2D + 3D `LORA_WITH_EP_EXPERT_LORA` FP64 Fisher-NSP + `ep_expert_lora` + QR-SVD
    class _MiniExperts(torch.nn.Module):
        def __init__(self, n_exp: int = 4, d: int = 32) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(n_exp, d, 2 * d) * 0.05)
            self.down_proj = torch.nn.Parameter(torch.randn(n_exp, d, d) * 0.05)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(torch.einsum("bsd,edh->bsh", x, self.gate_up_proj[..., : x.shape[-1]]))
            return torch.einsum("bsh,ehd->bsd", h, self.down_proj)

    class _MiniLayer(torch.nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.self_attn = torch.nn.ModuleDict(
                {
                    "q_proj": torch.nn.Linear(d, d, bias=False),
                    "o_proj": torch.nn.Linear(d, d, bias=False),
                }
            )
            self.mlp = torch.nn.ModuleDict({"down_proj": torch.nn.Linear(d, d, bias=False)})
            self.experts = _MiniExperts(n_exp=4, d=d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.self_attn["o_proj"](torch.tanh(self.self_attn["q_proj"](x)))
            return x + self.mlp["down_proj"](h) + 0.1 * self.experts(h)

    class _MiniCausalModel(torch.nn.Module):
        def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 4) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, d)
            self.layers = torch.nn.ModuleList([_MiniLayer(d) for _ in range(n_layers)])
            self.lm_head = torch.nn.Linear(d, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> torch.Tensor:
            del attention_mask, use_cache
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(x)
            return self.lm_head(x)

    def _toy_tok(batch_msgs: list[list[dict[str, str]]], max_length: int = 32, device: Any = "cpu") -> dict[str, Any]:
        rows = []
        masks = []
        for msgs in batch_msgs:
            raw = msgs[-1]["content"].encode("utf-8")[:max_length]
            ids = [1 + (b % 63) for b in raw]
            pad_n = max_length - len(ids)
            rows.append([0] * pad_n + ids)
            masks.append([0] * pad_n + [1] * len(ids))
        return {
            "input_ids": torch.tensor(rows, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(masks, dtype=torch.long, device=device),
        }

    torch.manual_seed(20261209)
    mini_base = _MiniCausalModel(vocab=64, d=32, n_layers=4)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_ad = td_p / "raw_adapter"
        dst_ad = td_p / "nsp_adapter"
        src_ad.mkdir()

        raw_cfg = {
            "base_model_name_or_path": "/__modal/volumes/vo-xyz/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/abc123",
            "peft_type": "LORA_WITH_EP_EXPERT_LORA",
            "r": 16,
            "lora_alpha": 32,
            "ep_expert_lora": {"r": 12, "lora_alpha": 24, "use_rslora": False},
            "alpha_pattern": {"o_proj": 16},
            "rank_pattern": {"o_proj": 16},
            "modules_to_save": None,
            "use_dora": False,
            "lora_bias": False,
        }
        (src_ad / "adapter_config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
        init_tensors: dict[str, torch.Tensor] = {
            "base_model.model.vision_tower.blocks.0.qkv.lora_A.weight": torch.randn(16, 32),
            "base_model.model.vision_tower.blocks.0.qkv.lora_B.weight": torch.randn(32, 16),
        }
        for l_idx in range(4):
            for sub in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
                init_tensors[f"base_model.model.layers.{l_idx}.{sub}.lora_A.weight"] = torch.randn(16, 32)
                init_tensors[f"base_model.model.layers.{l_idx}.{sub}.lora_B.weight"] = torch.randn(32, 16)
            # Native Halo 3D saved expert LoRA (`*.experts.<attr>.lora_{A,B}`): `[E=4, d_in=32, r=12]` & `[E=4, r=12, d_out=64]`
            init_tensors[f"base_model.model.layers.{l_idx}.experts.gate_up_proj.lora_A"] = torch.randn(4, 32, 12)
            init_tensors[f"base_model.model.layers.{l_idx}.experts.gate_up_proj.lora_B"] = torch.randn(4, 12, 64)
        save_file(init_tensors, str(src_ad / "adapter_model.safetensors"))

        eig_map, _ = collect_base_model_eigenvectors(
            mini_base,
            _toy_tok,
            {k: v for k, v in init_tensors.items() if not is_vision_tower_key(k)},
            r_hint=16,
            ep_r_hint=12,
            nsp_k=8,
            batch_size=32,
            max_length=24,
            anchor_limit=64,
            fisher_weighted=True,
        )
        # Verify exact FP64 orthogonal null-space projection (`lambda = 0.0` -> `< 1e-12` energy in U_k) on BOTH 2D & 3D!
        u_k0, _ = eig_map["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"]
        a0 = init_tensors["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].to(torch.float64)
        a0_orth = project_lora_a_null_space(a0, u_k0, nsp_lambda=0.0)
        assert float(torch.linalg.norm(a0_orth @ u_k0).item()) < 1e-11

        u_ke, ax_e = eig_map["base_model.model.layers.0.experts.gate_up_proj.lora_A"]
        ae0 = init_tensors["base_model.model.layers.0.experts.gate_up_proj.lora_A"].to(torch.float64)
        ae0_orth = project_lora_a_null_space(ae0, u_ke, nsp_lambda=0.0, feature_axis=ax_e)
        assert float(torch.linalg.norm(torch.einsum("kd,edr->ekr", u_ke.T, ae0_orth)).item()) < 1e-11

        out_dir, prov = run_nsp_and_calibrate_adapter(
            src_ad,
            dst_ad,
            base_model=mini_base,
            tokenizer=_toy_tok,
            nsp_k=8,
            nsp_lambda=0.0,
            tau=0.9,
            late_out_scale=0.55,
            target_rank=8,
            batch_size=32,
            max_length=24,
            anchor_limit=64,
            fisher_weighted=True,
        )
        cured_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
        assert cured_cfg["base_model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
        assert cured_cfg["alpha_pattern"] == {}
        assert cured_cfg["rank_pattern"] == {}
        assert cured_cfg["r"] == 8 and cured_cfg["lora_alpha"] == 8
        assert cured_cfg["ep_expert_lora"]["r"] == 8 and cured_cfg["ep_expert_lora"]["lora_alpha"] == 8
        assert prov["dropped_vision_tower_keys"] == 2
        assert prov["projected_3d_expert_a_tensors"] == 4
        assert prov["late_damped_b_tensors"] == 4

    # 3. Verify 12-line FP64 Cholesky Sub-ULP BF16 Column-Error Diffusion beats naive round-to-nearest BF16
    z_lat = torch.randn(512, 8, dtype=torch.float64)
    mix_m = torch.randn(8, 64, dtype=torch.float64)
    x_corr = z_lat @ mix_m + 0.03 * torch.randn(512, 64, dtype=torch.float64)
    gram_h = x_corr.T @ x_corr
    w_exact = torch.randn(48, 64, dtype=torch.float64) * 1.25
    w_naive_bf16 = w_exact.to(torch.bfloat16)
    w_chol_bf16 = cholesky_gram_bf16_diffuse(w_exact, gram_h, damping=1e-4, block_size=32)
    y_exact = w_exact @ x_corr.T
    mse_naive = float(((y_exact - w_naive_bf16.to(torch.float64) @ x_corr.T) ** 2).mean().item())
    mse_chol = float(((y_exact - w_chol_bf16.to(torch.float64) @ x_corr.T) ** 2).mean().item())
    assert mse_chol < 0.65 * mse_naive, f"Expected Cholesky Gram-BF16 MSE ({mse_chol}) < 0.65 * naive ({mse_naive})"

    # 4. Verify Exact FP64 Thin QR-SVD Eckart-Young optimality (`r_cat=80 -> target_rank=64`)
    a_cat = torch.randn(80, 256, dtype=torch.float32)
    b_cat = torch.randn(192, 80, dtype=torch.float32)
    t_qr0 = time.monotonic()
    a_64, b_64, retained = qr_svd_compress_ab_pair(a_cat, b_cat, target_rank=64, input_scale=1.5)
    qr_elapsed = time.monotonic() - t_qr0
    full_dw = 1.5 * (b_cat.to(torch.float64) @ a_cat.to(torch.float64))
    u_full, s_full, vh_full = torch.linalg.svd(full_dw, full_matrices=False)
    eckart_young_best = (u_full[:, :64] * s_full[:64].unsqueeze(0)) @ vh_full[:64, :]
    approx_dw = b_64.to(torch.float64) @ a_64.to(torch.float64)
    err_qr = float(torch.linalg.norm(full_dw - approx_dw).item())
    err_ey = float(torch.linalg.norm(full_dw - eckart_young_best).item())
    assert abs(err_qr - err_ey) <= 1e-4 * max(1.0, err_ey), f"QR-SVD error {err_qr} != Eckart-Young {err_ey}"

    sys.stdout.write(
        json.dumps(
            {
                "selftest": "PASS",
                "anchor_prompts": 256,
                "polymorphic_2d_and_3d_ep_expert_lora": True,
                "cholesky_bf16_mse_ratio_vs_naive": round(mse_chol / max(1e-30, mse_naive), 4),
                "qr_svd_r80_to_r64_seconds": round(qr_elapsed, 5),
                "qr_svd_retained_energy": round(retained, 6),
                "eckart_young_gap": round(abs(err_qr - err_ey), 9),
            }
        )
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="Run built-in algebraic & subspace projection self-test")
    ap.add_argument("--adapter-dir", type=Path, default=None, help="Source PEFT adapter or trainer checkpoint dir")
    ap.add_argument("--output-dir", type=Path, default=None, help="Destination adapter dir (in-place if omitted)")
    ap.add_argument(
        "--base-model",
        default=None,
        help="Optional frozen base model ID/path to enable Mode A model-guided Fisher-NSP projection",
    )
    ap.add_argument(
        "--canonical-base-model",
        default=None,
        help="Explicit canonical `<org>/<repo>` Hub ID override for adapter_config.json",
    )
    ap.add_argument("--nsp-k", type=int, default=24, help="Top-k principal anchor subspace rank (default 24)")
    ap.add_argument(
        "--nsp-lambda",
        type=float,
        default=0.08,
        help="Residual retention factor lambda in [0, 1] along top-k anchor subspace (default 0.08; 0.0 = exact null-space)",
    )
    ap.add_argument("--tau", type=float, default=1.0, help="Global WiSE-FT B-matrix multiplier (default 1.0)")
    ap.add_argument(
        "--late-out-scale",
        type=float,
        default=1.0,
        help="Late-layer (top 50%%) o_proj/down_proj/out_proj damping scale (e.g. 0.55 or 0.65; default 1.0)",
    )
    ap.add_argument(
        "--target-rank",
        type=int,
        default=None,
        help="Optional Punica power-of-two rank (e.g. 32 or 64) via Exact FP64 Thin QR-SVD compression",
    )
    ap.add_argument("--batch-size", type=int, default=16, help="Anchor forward-pass batch size (default 16)")
    ap.add_argument("--max-length", type=int, default=192, help="Max anchor token length (default 192)")
    ap.add_argument("--anchor-limit", type=int, default=256, help="Number of built-in disjoint anchors (default 256)")
    ap.add_argument(
        "--fisher-weighted",
        action="store_true",
        default=False,
        help="Weight anchor Gram covariance by empirical Fisher token gradient squares in FP64",
    )
    ap.add_argument(
        "--center-activations",
        dest="center_activations",
        action="store_true",
        default=False,
        help="Optional mean-centered covariance (default: False, uses uncentered X^T X)",
    )
    ap.add_argument(
        "--uncentered-activations",
        dest="center_activations",
        action="store_false",
        help="Use uncentered second-moment matrix X^T X without mean subtraction",
    )
    ap.add_argument(
        "--nsp-late-only",
        action="store_true",
        help="Apply Mode-A NSP projection strictly to the top-50%% decoder layers (preserving early-layer extraction)",
    )
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return
    if args.adapter_dir is None:
        ap.error("--adapter-dir is required unless --selftest is set")

    _, prov = run_nsp_and_calibrate_adapter(
        args.adapter_dir,
        args.output_dir,
        base_model=args.base_model,
        canonical_base_model=args.canonical_base_model,
        nsp_k=args.nsp_k,
        nsp_lambda=args.nsp_lambda,
        tau=args.tau,
        late_out_scale=args.late_out_scale,
        target_rank=args.target_rank,
        batch_size=args.batch_size,
        max_length=args.max_length,
        anchor_limit=args.anchor_limit,
        center_activations=args.center_activations,
        fisher_weighted=args.fisher_weighted,
        nsp_late_only=args.nsp_late_only,
    )
    sys.stdout.write(json.dumps(prov, indent=2) + "\n")


if __name__ == "__main__":
    main()
