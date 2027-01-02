# Larp-Navi

🌐 [Português (BR)](README.md) | **English**

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Base: LarpCity v1.3.1-amd-rc.4](https://img.shields.io/badge/base-LarpCity%20v1.3.1--amd--rc.4-informational)](https://github.com/larpcity/larp)
[![Target: AMD RDNA 1 (Navi 10 / 14)](https://img.shields.io/badge/target-AMD%20RDNA%201%20(RX%205000)-red)](CREDITS.md)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20this%20project-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/kazin1898)

**Larp-Navi** is a community fork of [LarpCity](https://github.com/larpcity/larp) focused on **AMD RDNA 1 GPUs** (RX 5500 XT, 5600 XT, 5700, and 5700 XT), which lack hardware Mesh Shaders and hardware Ray Tracing. It is built on **LarpCity v1.3.1-amd-rc.4** with **`larp-nomesh-patch`**.

> **Disclaimer:** This repository and its release packages contain **no game files**. You must supply your own legal copy of the game. This project is not affiliated with or endorsed by the game's developer or publisher.

> [!NOTE]
> **About this project:** I work on **Larp-Navi** purely for fun and have no obligations toward the project. The original goal was just to make a private build so I could play on my own weaker GPU, and it ended up growing far beyond what I initially intended. Thank you so much to everyone for the support!

---

## Current Release: v17.7

[**Download Larp-Navi-v17.7-RDNA1.zip**](https://github.com/kazin1898/Larp-Navi/releases/download/v17.7/Larp-Navi-v17.7-RDNA1.zip) · [Release Notes & SHA256SUMS.txt](https://github.com/kazin1898/Larp-Navi/releases/tag/v17.7) · [Installation](#installation-rdna-1) · [Building](BUILD.en.md)

> **Shader cache notice:** upgrading from **v17.5 or v17.6** requires **ZERO shader recompilation (`Cache: NONE`)**. Upgrading from v17.4 or earlier rebuilds the shader cache once (inherited from the v17.5 RDNA 1 translator upgrades and Issues #13/#14 fixes).

### v17.7 — Deep CPU Scheduling, SSD L2 Streaming Cache, Audio & FastMesh Optimizations (Zero Visual Downgrades)

- **Role-based CPU thread placement + MMCSS `"Games"` & background isolation (`larp-hle` / `larp-gpu`):**
  - Automatically spreads frame-critical threads across physical cores (`SetThreadIdealProcessorEx` + soft `SetThreadSelectedCpuSets` on asymmetric CPUs + MMCSS `"Games"`), while isolating background workers (pipeline compiles, blob writers, resource reaper, sweep, and elevated-priority XMA/DSP audio threads) onto secondary/SMT cores so they stop preempting `Subrender`/`Render`.
  - Disables silent D3D12 driver background shader recompilation stalls via `ID3D12Device6::SetBackgroundProcessingMode(DISABLE_BACKGROUND_WORK)` when Windows Developer Mode allows it (`LARP_DRIVER_BG_WORK=1` restores default).
  - Bulk little-endian audio block copy in `audio.rs::step` and lock/clone elision in `attach_heap_views`.
- **Persistent SSD L2 `zlib` block cache for DirectStorage (`cache/dstorage_zlib`):**
  - Caches decoded plain-`ZLIB` streaming blocks (`32 KiB..=4 MiB`, CRC-32 verified, non-rotational drives only, `8 GiB` default cap via `LARP_ZLIB_CACHE_GB` keeping at least `10 GiB` free), slashing CPU decompression load during city traversal and cutting gameplay hitches to **0 across 12+ consecutive minutes** on RX 5500 XT + Ryzen 5 5500.
- **Zero-visual-loss FastMesh (`mesh_emu`) & GPU submission gains:**
  - **Windowed sorting (`OPAQUE_SORT_WINDOW = 64`) for opaque G-buffer draws (`opaque_dw` / class 3)** guarded by `DepthBias == 0` and safe stencil state + **binding-locality secondary sort keys** in Phase 2 (compute), Phase 3 (raster), and jumbo refill — cutting PSO switches by **~20%** and Root Signature switches by **~18%–20%** in dense `7k–11k` draw scenes while preserving macro front-to-back Early-Z culling.
  - **VRAM-neutral `mesh_emu` pool rebalance (`36 MiB` arena + `19` jumbo slots + 75% direct cap)** keeping zero extra VRAM while reducing `ring_full` flushes.
  - **`copyback::behind` inlining on submission-final `ends_at_write` lists:** absorbs `~5.8` readback lists/frame directly into the final open graphics command list, eliminating extra `ExecuteCommandLists`/`Signal` splits and reducing `between lists` bubbles.
- **CPU recording hotpaths (`Subrender` / `tablefill` / `draw.rs`):**
  - Expanded per-thread descriptor-table layout cache from `64 → 256` slots with Fibonacci hashing (`tablefill.rs`), `LocalScratch` caching `(heap_key, view)` with `LOCAL_CARVE = 4096` (~60,000 fewer `HashMap` lookups and 4× fewer `HostList::scratch` locks per frame), and removal of redundant `heapfeed::holds` checks in `bytes_word_of_cached` (~90,000 fewer `Acquire` loads/frame).
- **New optional live F10 toggle: `Heat haze`:**
  - Enabled by default (zero default visual change); toggling it off skips the heat-haze mask + displacement pass live without restarting, translated across all 11 locales.

## Changelog

### v17.6 — Indoor Phone Fix (#16), Real-Time Planar Mirror Reflections & Contextual Keymapping UI

- **Fixed phone screen fading to black indoors (Fixes #16):**
  - Exposure-adaptive floor (`LARP_AMBIENT_EMITTERS=1.0`, `RUNTIME_ONLY`, `< 0.01 ms`) running right after `LightMixOutputCS_Scene_Emitters` and `LightMixOutputCS_Scene_Lights` when hardware RT is off, estimating ambient incident irradiance from the title's own `1×1` `PS_CalculateExposure` buffer and evaluating the exact Schlick auto-brightness curve.
  - Leaves outdoors, turned-off emitters, and non-auto-brightness emitters bit-exact untouched while keeping the phone screen crisp in dark houses, lit stores, and at night (no 8-second fade-to-black).
- **Real-time planar mirror reflections on non-RT GPUs (`LARP_AMBIENT_MIRROR=1.0`, `RUNTIME_ONLY`):**
  - Lightweight `MirrorPass` (`vs_5_1` + `ps_5_1`, `BLEND_OP_MAX`, `< 0.03 ms` inside the mirror scissor rect) right after `ps_mirror_volumetric_scattering_transmittance` and before `ps_mirror_taa_default`.
  - Injects room ambient irradiance (`ambient::around()`) with **8-tap depth AO** and **overhead hemisphere shading** over the game's already rasterized planar mirror G-Buffer, smoothly anti-aliased by mirror TAA with zero double-counting while keeping sunlight, lamps, sky, and outdoor mirrors untouched.
- **Contextual per-action KB/M keymapping & built-in Seletor Keymapping UI (`v17.6.0.0`):**
  - Independent on-foot and vehicle bindings (`foot_*` / `veh_*`) in `larp-hle` with a context-transition latch, letting players bind reload, melee, and handbrake to separate keys instead of sharing a single controller button.
  - Built-in **Keymapping** tab in `Larp-Navi Seletor.exe` to search, bind, reset, and save controls directly into `controls.ini` (with updated `controls.example.ini`).

### v17.5 — 100% Native RDNA 1 Translator, CPU/GPU Gains & Visual Fixes (#13, #14 & Doorway Glow)

- **100% native RDNA 1 shader translator (zero legacy external shader replacements):**
  - Retired all 8 legacy external shader replacements — Larp-Navi now runs 100% on its native RDNA 1 DXIL translator.
  - New RDNA 1 translator passes (`T1–T5` + Mina #3): compute workgroup expansion (`numthreads(512,1,1)`) + loop-invariant hoisting (`fd465200`: **~−0.60 ms** GPU), uniform flag region guarding (`6318f669`: **−0.135 ms** GPU), NaN-split relaxation, and broader `wave_uniform_set` analysis.
  - **Smarter shader cache & manifest (`S1–S4`):** cache identity now tracks `larp-shader` independently (`larp-gpu`-only updates preserve 100% of compiled shaders) plus **53+ `RUNTIME_ONLY` environment variables**.
- **Hardware-verified visual fixes (zero visual downgrades):**
  - **Fixed white vehicle tires (`Fixes #13`):** reverted AMD RDNA from DXIL `FMad` in `norm_quotient`/`Snorm` back to the exact division-free integer shift path + backward sign-of-zero observer analysis (`sz_obs` → 1-cycle `!dx.precise FMad(a, b, +0.0)` before `rcp`/`fdiv`).
  - **Fixed Jason's half-open left eyelid (`Fixes #14`):** `LARP_NATIVE_F16=1` now defaults to `PixelOnly` mode (keeping full SM 6.2 `half` speedups on pixel shaders while keeping CS/VS/MS facial rigs and neural deformers on exact `f32 + F16_HW_CVT`; `LARP_NATIVE_F16=all` opts in to all stages).
  - **Fixed white/milky character rim-glow at doorways & porches:** single-dispatch proportional luminance clamp (`LARP_AMBIENT_AUX_CAP=1.0`, `< 0.15 ms`) across the 5 auxiliary light UAVs written by `CS_ScreenProbes_TemporalResolve` + tightened non-RT diffuse cap (`LARP_AMBIENT_CAP=1.5`) and `R8G8_UNORM` support in `zero_kind` (`LARP_AMBIENT_ONLY=fast`).
  - **Full `RUNTIME_ONLY` parity for community Issues #2/#4/#6/#8/#10.**
- **CPU, Copy Queue & GPU pipeline gains:**
  - CPU recording hotpaths (`A1–A5`) + hybrid heap-views pre-warm/delta attach for dense city traffic (`7.5k–9.5k+` draws/frame).
  - Early Copy Queue send + `(host, subresource)` upload deduplication in `object_send` (**~394k** redundant uploads eliminated/session), AMD `PreGraphics` coalescing, and depth-only Phase-3 PSO sorting (`B2/B3/B4`).

### v17.4 — RDNA 1 Shader Compiler, Memory/Streaming, 1-Pass Depth Twins, 1024-Draw FastMesh & Community Fixes

- **RDNA 1 Shader Compiler (zero visual downgrades):**
  - **NaN-checked `legacy_mul` fast path + `SV_Position` unlock & `FMad` fusion:** cuts chained float multiply and `mat4*vec4` costs dramatically on RDNA 1 (**>50%–70%** faster in shader microbenchmarks).
  - **RDNA 2 IEEE division (`v_div_scale`/`fmas`/`fixup`) → single `!dx.precise fdiv`:** collapses ~123 emulated DXIL ops into 1 precise hardware division.
  - **Native RDNA 1 ops:** `WaveSize(32)` compute hint, preserved `v_mul_u24/i24`, hardware `Ubfe`/`Ibfe` and `IMin`/`IMax`/`UMin`/`UMax`, native `f16` `pkrtz`, FMA `norm_quotient`, and removal of redundant `UMin` clamps on native Windows AMD buffers and `MESH_EMU_SPACE`.
  - **Better loads & FastMesh VS rescue:** SGPR-capped loop SRV hoisting, broader raw-load coalescing (including `Select` handles and view-heap granules), post-DCE FastMesh VS rescue when LDS is unused, and `v_readfirstlane_b32`.
- **GPU, FastMesh & Depth Twins:**
  - **Single-pass Depth Twins (`TwinOut::OnePass` via `SV_StencilRef`):** writes depth and stencil in one pass with batched barriers (`own_use_pair`), cutting depth-twin pass time by **~25%–30%**.
  - **Expanded FastMesh Arena (`512 → 1024` draws/batch) + Half-Ring Jumbo Refill + 2-barrier `PREP_ARENA_BATCH`:** cuts `mesh emulation compute` by **>30%** and reduces arena `ring_full` stalls by **>85%**.
  - **Tiled LDS Ambient GI:** cuts ambient radiance pass cost by nearly **40%**.
- **CPU, Memory, Copy Queue & Streaming:**
  - **4 KiB AES-NI page-hash sparse copy + `LARP_OWNED_MAPPED=0` default:** skips **~86%–96%** of unchanged `bufobj` bytes without thrashing CPU L3 cache, paired with early Copy Queue dispatch at submission start.
  - **32 MiB committed-block recycle cache in `pager`:** cuts page faults by **up to ~50%** during steady traversal and reduces `VirtualFree`/`VirtualAlloc` streaming churn.
  - **Async background texture compaction (`LARP_COMPACT_TEXTURES`):** moves `CreatePlacedResource` spikes off the submission thread.
  - **Leaner recording & descriptors:** lock-free `flush_mesh_emu`, `LocalScratch`, in-place zero-seqlock transient tables, elimination of tens of thousands of COM `GetGPUVirtualAddress()` calls per frame, async `Host::sweep`, non-sticky `sparse.rs` with zero false unmap waits (**−22%** queue waits), and split `pieces` copy queue lock.
- **Community Fixes (Issues #4 & #5):**
  - Community Issue #4 patches (mesh dispatch race, FSR FG car ghosting, ambient steady/memory, clean window close, optional camera light) plus uncapped 2M view heap on Tier 3 AMD GPUs and parameterized shader switches (Issue #5).

### v17.3 — Hardware Wave Bit-Count FastMesh, Async Compute Pre-Flush, Exact `Saturate`/`med3` + `f16` Safe FMad & Upstream Ports

- **Hardware Wave Bit-Count FastMesh Compaction (RDNA 1):**
  - Replaces both DPP butterfly reductions in the FastMesh shader epilogue with single-cycle RDNA hardware intrinsics (`WavePrefixBitCount` / `v_mbcnt`, `WaveAllBitCount` / `s_bcnt1`, and `WaveIsFirstLane` / `s_ff1`), validated through `dxil.dll` + `dxc` — cutting **`mesh emulation compute` by −32% to −41%** (`1.65–1.91 ms → 1.12 ms`).
  - VRAM-neutral `arena_pool_plan` rebalance: expands **`jumbo_slots` from `16 → 19`** within the same `≤ 321 MiB` memory budget, cutting jumbo slot wraps by **−30% to −50%**.
- **Queue Scheduling, Async Compute & Inline Copyback:**
  - Under `LARP_ASYNC_COMPUTE=1`, flushes pre-upload sends (`PreGraphics::flush` + `sends_signal`) immediately behind upload lists instead of delaying them behind the heavy graphics pass — cutting **`between lists` by −1.54 to −2.30 ms/frame** (`10.00–10.75 ms → 8.46 ms`) and slashing cross-queue stalls (`waits of several kinds`: `0.48–0.76 → 0.12 ms`).
  - **Inlined `copyback::behind`:** records readbacks directly into the final open graphics command list before `ExecuteCommandLists` (`~5.2–6.9` lists saved/frame).
  - Lightweight `queues/frame` telemetry under `LARP_CARD_TIMES=1` and fix for the `WARMING` `E_ABORT` short-circuit on `mesh-fast-cs` disk cache hits (eliminating >26,500 bogus refusal log lines and warming `mesh-fast-gfx` on disk too).
- **Shader Compiler (zero visual downgrades, IEEE/NaN-safe):**
  - **`f16` & cross-block Safe Non-Strict `FMad`:** extends `contract_non_strict_fmad` to `half` (`dx.op.tertiary.f16(46)`) and single-use cross-block `FMul` (outside loops or with a constant factor), plus bit-exact `half` sign negation, power-of-2 `SDiv`, and `dx.op.unary.f16` (`Saturate`/`FAbs`) folds.
  - **Exact `Saturate` & `v_med3_f32` / `f16` folds:** unlocks 100% IEEE/NaN bit-exact `FMin(FMax(x, 0), 1) → Saturate(x)` and `med3` collapses under `allow_fmad_contract` (AMD default without `fast_fp`), speeding up the `#1` game compute shader (`39f0e9aeb156a61c`) from `1.99–2.05 ms → 1.75–1.92 ms`.
- **Upstream Performance Ports (`#5573`, `#5664`, `#2264`, `#4169`, `#5602`):**
  - Thread-affine reset-allocator pool (`#5573`) + lock-free atomic `recording` flag; lock-free atomic `HeapPass` before `WHOLE_PASS` mutex (`#5664`); runtime AVX2+FMA complex MAC in partitioned audio DSP convolution (`#2264`); packed linear texture copy batching `≤ 64 KiB` (`#4169`); and `fence_wait_detour` `WaitOnAddress` timeout raised from `1 ms → 25 ms` (`#5602`).

### v17.2 — FastMesh Linear Arena, Deferred Close + Light-List Absorption, Safe FMad & 3× Faster Ambient GI

- **Double-Buffered FastMesh Linear Arena + Arena-Aware Pool Rebalance (`LARP_MESH_ARENA=1`):**
  - Double-buffered GPU-allocated linear index arena (`fast_arena[2]`, `2 × 32 MiB`, up to **512 draws per batch**) for all `indices_only` FastMesh draws (compacted & order-preserving blended, direct & indirect), tunable via `LARP_MESH_ARENA_MB`.
  - VRAM-neutral `arena_pool_plan`: reclaims unused `fast_arena` and regular-slot `compact` headroom to expand **`jumbo_slots` from `4 → 16` (4×)** and **`regular_slots` from `8 → 13`** within the exact same memory budget (`~321 MiB`), cutting `mesh_emu` flushes from ~114–143 down to **`~51–64`/frame** (**−55% to −64%**), slashing `ring_full` by **−80%** (`reg = 0`), and boosting `avg_batch` to **`101–145` draws/flush**.
- **Command List Coalescing + Deferred Close (`LARP_MERGE_LISTS=1`):**
  - Lazy `cut` / `end_at_write` and deferred lightweight recording (`LightBuf`: barriers, clears, texture copies, resolves, bottom-of-pipe writes) coalesced at submission time.
  - **Deferred Close** on heavy graphics lists: runs recording-thread close finalization (`flush_mesh_emu`, `query::close`, `at_close.run`) at title `Close()`, keeping the host command list open until `ExecuteCommandLists` so **~64–78 trailing light lists/frame** are absorbed directly into the preceding heavy list (strictly preserving `ends_at_write` fences and `Repeat::syncs`), dropping total graphics command lists from **~214 → ~89–97/frame (−56%)** and cutting `list start` and `lists of one submission` roughly in half.
- **Shader Compiler, Root Flags & Ambient GI (zero visual downgrades):**
  - **Safe Non-Strict `FMad` (`LARP_SAFE_FMAD=1`) + exact IEEE/NaN-safe float folds:** enables safe `FMad` contraction (including `Sub(Mul, b)` / `Sub(a, Mul)`) and exact float simplifications on RDNA 1 without `nnan`/`ninf`, protecting `SV_Position`/`SV_Depth*` and transcendentals — speeding up hot compute shaders by **6%–20%** with zero fireflies.
  - **Upstream PR `#5497` (`DATA_STATIC_WHILE_SET_AT_EXECUTE`):** marks read-only root descriptors (`SLOT_STRIDES`, `SLOT_SHIFTS`, and Phase 3 `mesh_emu` VS SRVs) for better D3D12 driver caching.
  - **~3× faster `ambient::gather` & `ambient::raise` (`0.79 ms → 0.25 ms`):** algebraic factorization + `[unroll(4)]` in `gather`'s 33M-iteration loop and cached per-probe linear depths (`POINTS_Z`), eliminating 4 scattered full-res depth loads/pixel in `raise` and `reflect_light` with bit-exact output.

### v17.1 — In-Shader FastMesh Compaction, Dedicated `pieces_copy_queue`, Live F10 Sliders & XeSS-FG / MVFG Fixes

- **GPU & Shader Performance (zero visual downgrades):**
  - **In-shader wave-atomic FastMesh compaction + contiguous `fast_ib_pool` + 128-slot ring (`LARP_MESH_FAST_COMPACT=1`):** compacts ~90% of fast mesh draws directly at the shader exit epilogue via per-lane `private_global` + wave atomics (`60/60` real GTA 6 mesh shaders validated through `dxil.dll`), unifying index buffers into a single contiguous resource (**1 barrier** instead of 51+), with scalar-bitmask `INIT_FAST_COMPACT` immune to AMD driver `32.0.21045` dynamic root-constant indexing bugs. Rebalanced to **`24 × 256 KiB`** (direct) + **`49 × 4 MiB`** (indirect under `4/4/40`, or **`37 × 4 MiB`** under `4/4/32`) in **−2 MiB less VRAM**.
  - **Dedicated `pieces_copy_queue` (`LARP_SPLIT_PIECES_COPY=1`) + queue coalescing & targeted barriers:** isolates lightweight sparse geometry uploads (`~0.29 MB`) from heavy buffer-object copies (`~22 MB/frame`), alongside queue run coalescing, targeted buffer barriers, `uint4` card shaders, and overlay upload pooling (#2268).
  - **Shader compiler & Wave32:** upstream PR #5460 (`t252` shift packing, Wave64/DXIL IR passes, mesh lowering) + Wave32 single-lane `wave_base` (`ed8fef0c` + `d2e46a63`) + `opt.rs` safety fixes.
- **Live F10 Menu Sliders & Unlocked In-Game Editing:**
  - New live F10 sliders for **Draw distance scale** (`20%–150%`), **Crowd density** (`0%–150%`), and **Traffic density** (`0%–150%`) across both classic and Performance tabs, translated across all 11 locales.
  - **Unlocked F10 controls:** Launcher v17.1 writes resolution, upscaler, scale, Frame Generation, and densities to `data\7952987A\settings.ini` instead of locking them with `LARP_*` env vars in `user.env`, allowing live switching in-game.
- **XeSS-FG, HUDless & MVFG Fixes:**
  - **XeSS-FG jitter/frame-drop fix:** increased `MAX_INPUT_COPIES` from `4` to `8` (preventing pool starvation alongside `xefg::kept_inputs`) and wired **real HUDless capture** with a GPU read-lease for XeSS-FG.
  - **Fence/lease HUDless capture + bar repaint:** prevents premature slot overwrites and border/bar artifacts in FSR-FG and MVFG.
  - **MVFG anti-flicker:** atomic scatter tie-breaking (`PASS == 8`), active pyramid bounds, and A/B resolution scaling while keeping v17.1 barrier optimizations.
- **Launcher v17.1 UX Polish:**
  - Safe first-run default (`Series S Native` + `1080p` + `AMD FSR 3.1 Quality` + `Frame Generation Off`).
  - `Larp-Navi.exe` opens the Seletor on first run if unconfigured and respects your saved Seletor profile afterwards.
  - Clearer section labels and contextual tips for `1440p` and Frame Generation.

### v17.0 — New Bilingual WPF Launcher + GitHub Auto-Updater + RDNA 1 & PengVIn Ports

- **New `Larp-Navi Seletor.exe` (hardware-accelerated WPF, zero external dependencies):**
  - Clean, compact dark UI (`Segoe UI Variable` + DirectWrite), 60 FPS animations (sliding pill indicators, custom dark rounded dropdowns), and instant **PT-BR / English** toggle.
  - **Full preset transparency:** **`RDNA 1 Tuned`** and **`Series S Native`** highlighted as **★ Recommended**, with a live summary of exactly what each preset cuts or keeps + side-by-side **"Compare all 3 presets"** modal.
  - **Output resolution selector** (`720p`, `936p`, `1080p`, `1440p`) with live internal render-resolution readout.
  - **Full upscaler support:** Intel XeSS, **AMD FSR 3.1** (all 6 quality scales from Ultra Performance to Native AA), and Native TAAU.
  - **Frame Generation with `MVFG 2x`** added alongside `MVFG 3x/4x/6x`, `XeSS-FG 2x/3x/4x + XeLL`, and `FSR 3.1 FG 2x`.
  - **Built-in `↻ Update` button (`kazin1898/Larp-Navi`):** checks GitHub Releases, validates ZIP + SHA-256, and updates cleanly while strictly preserving `data\7952987A\saves`, `game-dir.txt`, `user.ps1`, `Larp-Navi Seletor.ini`, `cache\`, and `logs\`.
  - **`⚙ Advanced` modal:** v17 engine flags (`LARP_OPT_SKIP_UNTOUCHED_LISTS=1` enabled by default, `LARP_ONE_QUEUE`, `LARP_CARD_TIMES`), built-in `user.ps1` editor, Game Folder picker, and `Open play.log`. Full mouse, keyboard, and Xbox/XInput controller support.
- **GPU, CPU & Memory Optimizations (zero visual downgrades):**
  - **VRAM-neutral 3-tier `mesh_emu` split-pool (`LARP_MESH_SPLIT_POOL=1`):** trades unused `output` buffers on `indices_only` fast draws to expand the ring from `34 regular + 4 jumbo` (`38` slots / `325 MiB`) to **`51 fast-only + 8 full + 4 jumbo` (`63` slots / `324 MiB`, −1 MiB VRAM)** — raising `avg_batch` from ~23 to `30–36.7` and cutting ~30% of Compute↔Graphics batch flushes.
  - **Layer upload list coalescing (`LARP_COALESCE_LAYER_LISTS=1`) + `LARP_OPT_SKIP_UNTOUCHED_LISTS=1`:** folds graphics-queue layer upload lists into the same `ExecuteCommandLists` submission, removing the `~2.25 ms` `mip handles' copies` bubble and trimming ~2.5–3 ms/frame of `between lists` idle time.
  - **Skip NVIDIA `191ecaed` shadow replacement on AMD by default:** native translator runs drastically faster on RDNA 1 (`~4.3 ms` → `< 0.26 ms`).
  - **Windows ports from `PengVIn-for-RDNA1`:**
    - `LARP_MESH_COMPACT_STREAMS=1`: compacts unused slow-path mesh outputs not read by the paired pixel shader.
    - `LARP_BVH_BOX_KEYS=1`: unsigned `u32` distance-key sorting for inline software BVH box hits on AMD.
    - `LARP_MESH_ROOT_DELTA=1`: root-binding delta reuse (`output`/`base`/`map`) in `mesh_emu`.
    - **`mimalloc` low-RAM tuning (`purge_delay=200 ms`, `page_commit_on_demand=1`):** cuts Windows process commit by ~0.8–2.1 GB on 16 GB RAM PCs.
    - **DirectStorage decoded `zlib` cache (`LARP_INFLATE_CACHE_MB`, 128 MiB auto on 16 GB RAM):** avoids repeated disk reads and zlib inflates on camera turns.
    - **Async audio DSP (`LARP_DSP_ASYNC=1`):** runs FFT convolution reverb on dedicated above-normal priority workers with safe `in_flight` drain on deactivate.
    - **`codegen-units = 1` + Fat LTO** in release builds (`−290 KB`, deeper cross-crate inlining).

### v16.9.1 — stability, hole-free terrain/shadows, and VRAM-neutral jumbo slots (`3c6e8e12`)

- **No black polygonal holes in terrain — VRAM-neutral jumbo slots (`LARP_MESH_EMU_JUMBO_MB=12`):** MeshEmu dedicates 4 × 12 MiB slow-path jumbo slots for heavy terrain/tessellation shaders (e.g., `795eb95b` at 25,088 B/group rises from 167/250 to **501 groups** with `capskip=0`), automatically trading regular ring slots to keep total MeshEmu pool memory at **325 MiB exact** (0 MiB extra VRAM under the launchers' `4/4/40` profile: 34 regular + 4 × 12 MiB jumbo).
- **Shadow, terrain, and distant-window fixes (Bug #2):**
  - Sun cascade point-sampling precision (`CS_MinMaxGenerateMipMaps`, `LARP_CASCADE_POINT=1` — fixes shadow flicker on sand/terrain, Issue #9).
  - Fixed immediate comparison sampler reduction bitmask (`0x180` cleared before setting `COMPARISON`).
  - Global AMD negated-branch rewrite (`LARP_AMD_BRANCHES=1`) while preserving loop-guard protection.
  - Synchronization barrier after `CS_DistanceWindowEmissivesCulling`.
- **Hardening against `a host command list did not close (0x80004005)` (Bug #1 — Issues #4 & #6):** strict Enhanced Barrier sanitization on `COMPUTE` command lists, `mesh_emu` `slot_map` synchronization, and richer diagnostics in `HostList::close`.
- **Defensive `XMemFreeDefault` guard:** validates pointer alignment and header integrity before freeing heap blocks (inspired by `PengVIn-for-RDNA1` `42967ae` / upstream `9006c5bc`).
- **In-game verified (RX 5500 XT 8 GB):** dirt-road polygonal holes and shadow flickers eliminated with zero graphic downgrades and no FPS regression (`18.3–20.6` native FPS / `35.5–40.7` with XeSS-FG 2×, `0` dropped draws).

## Changelog (v16.x)

### v16.9 — AMD terrain branches (`918d0895`)
- Reused the AMD direct-branch workaround for 24 terrain shader variants while keeping the loop guard intact.
- Both launchers configured 6 MiB output / 4 MiB compact / 32 ring slots (250 groups at 25,088 B/group, up from 167).
- Included **v16.8** (`992974ad`): clearing discarded pooled color textures on eligible RX 5000 GPUs (`LARP_ALIAS_CLEAR_UAV=color`).

### v16.7 — LumeGX-RDNA1 and larp-more-better ports, GPU upload heaps on Windows 11 23H2 (`ac7dc0b4`)
Everything below is **on by default**; each item lists its kill switch. The launchers (`Larp-Navi Seletor.exe`, `Larp-Navi.exe`) rewrite `user.env` on every launch, so place kill switches in **`user.ps1`** next to `user.env` (create it; `bin\launch.ps1` runs it after reading `user.env`, and no launcher touches it), one per line — e.g. `$env:LARP_FED_MAPPED = '0'`. Only when launching `series-s.cmd` with a custom `user.env` should `NAME=0` go directly into `user.env`.
- **BCPack AVX2 decoder** (larp-more-better `309fb14`): bit-exact match with the previous decoder. `LARP_BCPACK_AVX2=0`. Rebuilds `cache\dstorage` once.
- **Mip/loaded textures created on the detiling thread** (larp-more-better `309fb14`): `LARP_MIPS_PRECREATE=0`.
- **Depth twins kept** (LumeGX-RDNA1 `d9b9e5e`): skips redundant copies between a depth texture and its twins. `LARP_TWIN_KEEP=0`.
- **8 LumeGX-RDNA1 shader replacements** (`d9b9e5e`, SonicRaT's shaders, LumeGX-RDNA1 #45): composite, exposure histogram, deferred & cloth lighting, local-light shadow masks. `LARP_LUMEGX_REPLACE=0`.
- **GPU upload heaps on Windows before 24H2** (`D3D12GPUUploadHeapsOnUnsupportedOS`): `LARP_GPU_UPLOAD_HEAPS=0`, `LARP_UPLOAD_HEAPS_OPT_IN=0`.
- **Fed graphics heap in CPU-mapped VRAM** (LumeGX-RDNA1 `d9b9e5e`, from ka1qux/clancy-larp): `LARP_FED_MAPPED=0`.
- **Requirements for the last two on Windows 11 23H2 (and earlier):** Windows **Developer Mode** (*Settings → System → For developers*) and **Resizable BAR / Smart Access Memory** enabled in BIOS. Without them, Windows declines upload heaps and the older copy path runs automatically. Windows 11 24H2+ supports upload heaps without opt-in.
- **Hitch flight recorder** (larp-more-better `5c6340c`): logs every frame ≥ 100 ms in `logs\play.log` with a hitch histogram. `LARP_FLIGHT_RECORDER=0`; `LARP_FLIGHT_RECORDER_MS` adjusts the threshold.
- Optional diagnostics (off by default): `LARP_PHASE_LOG=<csv>`, `LARP_SAMPLE=<start s>,<seconds>`, `LARP_RECORD_TIMES=1`. Details in [`docs/environment-variables.md`](docs/environment-variables.md).
- Troubleshooting: visual glitch → try `LARP_LUMEGX_REPLACE=0` first; black screen, freeze, or device removed → `LARP_FED_MAPPED=0`, then `LARP_GPU_UPLOAD_HEAPS=0`.

### v16.4 — Hide cursor while playing with a controller (`0ec16b3a`)
- **`LARP_HIDE_CURSOR=auto|always|never`** (default `auto`): hides the Windows cursor over the game window when the last input came from a controller; moving the mouse restores it.
- **`LARP_KBM=0`**: controller-only mode (disables mouse/keyboard game input while keeping the runtime F10 menu working).

### v16.3 & v16.2 — `PREP_FAST_BATCH` AMD driver fix (`42d0fca2`, `abc6dd9f`)
- Fixed per-lane dynamic root-constant indexing on AMD driver 32.0.21045 via an `[unroll]` constant-index select loop, preventing stretched geometry and `DXGI_ERROR_DEVICE_HUNG 0x887A0006`.

Earlier: **v16** (`3c17f8c3`) VRAM reclaim and MeshEmu Turbo; **v15** (`26cb0882`) native SM 6.2 half/i16 DXIL (`LARP_NATIVE_F16=1`).

---

## Performance (measured)

Test system: Ryzen 5 5500, 16 GB RAM, Radeon RX 5500 XT 8 GB (Navi 14), AMD driver 32.0.21045.29003. Preset: **Xbox Series S native** (stock in-game settings, no downgrades), **1920×1080**, **AMD FSR 3.1 Native AA (100%)** unless noted. "Real" = rendered frames/s; "presented" includes generated frames.

| Build | Upscaler / Frame Generation | Real FPS | Presented FPS |
|---|---|---|---|
| v16 (`3c17f8c3`) | FSR 3.1 Native AA, FG off | 13.2 (with v16 glitches) | = real |
| v16.2 (`abc6dd9f`) | FSR 3.1 Native AA, FG off | 14.1 (median 14.0, 724 s) | = real |
| v16.2 (`abc6dd9f`) | FSR 3.1 Native AA + XeSS-FG 2× + XeLL | 13.4 | ~26.9 |
| v16.2 (`abc6dd9f`) | XeSS Quality (67%), FG off | 16.4 | = real |
| v16.3 (`42d0fca2`) | FSR 3.1 Native AA, FG off | 13.7–14.0 (3 runs) | = real |
| v16.9.1 (`3c6e8e12`) | XeSS Quality (67%) + XeSS-FG 2× (free roam, warm) | **18.3–20.6** | **35.5–40.7** |

### Known Limitations
- **~14 real FPS at native 1080p on an RX 5500 XT (GPU-bound)**; ~18–21 real FPS (~36–41 presented with XeSS-FG 2×) at XeSS Quality 67%.
- Primarily tested on an RX 5500 XT 8 GB; other RDNA 1 GPUs (RX 5600 XT / 5700 / 5700 XT) have less direct test coverage.
- First launch after updating takes longer while the pipeline cache (~85,000 pipelines) and `cache\dstorage` rebuild once.

---

## Launchers

Two small Windows launchers sit in the package root. **`Larp-Navi Seletor.exe` is the main entry point**; both can be added to Steam as non-Steam games. `series-s.cmd` (with your own `user.env`) is the manual/advanced path. Source in [`launcher/`](launcher/) (C#, compiled with built-in .NET Framework 4 `csc.exe`).

- **`Larp-Navi Seletor.exe`** — modern bilingual (PT-BR / EN) WPF launcher with transparent preset comparison, output resolution (`720p`/`936p`/`1080p`/`1440p`), full XeSS/FSR 3.1/TAAU upscaling, Frame Generation (including `MVFG 2x`), controller-only mode, **built-in contextual Keymapping editor (`controls.ini`)**, `user.ps1` editor, log viewer, and built-in GitHub auto-updater. Navigable via mouse, keyboard, or XInput controller. Saves picks in `Larp-Navi Seletor.ini`. Log: `logs\larp-navi-seletor.log`.
- **`Larp-Navi.exe`** — one-click launcher (`2 / 8 / 1`: Series S native + FSR 3.1 Native AA + XeSS-FG 2× + XeLL). Log: `logs\larp-navi-launcher.log`.
- **First run:** if `game-dir.txt` is missing or invalid, both launchers open the Windows folder picker to locate `game_scarlett_master.exe`.
- **`--sem-mouse`** (either launcher): appends `LARP_KBM=0` to `user.env` for controller-only play.
- Both launchers rewrite `user.env` and `settings.ini` on every run; put persistent overrides in `user.ps1` or use `series-s.cmd`.

---

## Highlights & RDNA 1 Optimizations (`v1` -> `v16.9.1`)

- **Software Mesh Shader Emulation & FastMesh (98%+ Coverage):** `larp-nomesh-patch` (`mesh_emu`) with `LARP_MESH_FAST=1`, `LARP_MESH_FAST_AMD=1`, stage-scoped Enhanced Barriers (`LARP_MESH_EMU_SYNC=precise`), root delta (`LARP_MESH_ROOT_DELTA=1`), and VRAM-neutral 12 MiB jumbo slow-path slots (`LARP_MESH_EMU_JUMBO_MB=12`).
- **True Hardware Async Compute:** `LARP_ASYNC_COMPUTE=1`, `LARP_SUBRENDER_WORKERS=5`, strict compute-list Enhanced Barrier sanitization, and anti-stutter pipeline scheduling (`LARP_PIPELINE_NO_HOLD=1`, `LARP_CULL_FIRST=1`, `LARP_PAGER_BACKOFF=1`).
- **Upscaling & Frame Generation:** Intel XeSS 3.0 SR (DP4a) with 1-pass HDR NaN/Inf sanitizer (`LARP_XESS_SANITIZE=1`), AMD FSR 3.1, Intel XeSS-FG + XeLL (`2x`–`4x`), AMD FSR 3.1 FG, and MVFG (`3x`–`6x`).
- **Shader Compiler & RDNA Native Float:** DXIL optimizer passes (`INT_RANGE`, `IDIOMS`, `GUARDS`, `WIDE`, `DOM_LOADS`), global AMD branch rewrite (`LARP_AMD_BRANCHES=1`), sun cascade point precision (`LARP_CASCADE_POINT=1`), native RDNA float/F16 (`LARP_RDNA_FLOAT=1`, `LARP_F16_HW_CVT=1`), and smart L0 cache recovery (`LARP_COHERENT_VIEWS=smart`).
- **8 GB VRAM Management:** Texture heap compaction (`LARP_COMPACT_TEXTURES=1`), `LARP_SHADOW_SLABS=1`, `LARP_SHED_DXIL=1`, `LARP_STREAM_NATIVE_POOL=1`, and discarded pooled color texture clearing (`LARP_ALIAS_CLEAR_UAV=color`).

---

## Installation (RDNA 1)

Requirements: Windows 10/11 x64, x86-64-v3 CPU, AMD RDNA 1 GPU, Microsoft Visual C++ Redistributable 2015–2022 x64, and your own legal copy of the game.

1. Download the ZIP from [**v17.7**](https://github.com/kazin1898/Larp-Navi/releases/tag/v17.7) (or click **`↻ Update`** inside `Larp-Navi Seletor.exe` if you are already on v17.0+). Verify its hash with `Get-FileHash .\Larp-Navi-v17.7-RDNA1.zip -Algorithm SHA256` against `SHA256SUMS.txt`. Unblock the ZIP in *Properties* if needed and extract to a **new** writable folder (not Program Files).
2. Open **`Larp-Navi Seletor.exe`**, select the folder containing `game_scarlett_master.exe`, pick your profile (and optionally customize bindings in the **Keymapping** tab), and click **PLAY** / **JOGAR**. Once configured, **`Larp-Navi.exe`** launches with your saved profile in one click.
3. Future releases can be installed directly via the **`↻ Update`** button inside `Larp-Navi Seletor.exe` (preserves saves, `game-dir.txt`, `user.ps1`, `controls.ini`, and shader cache).

**Updating:** keep your previous installation folder and make a separate backup of `data\`. Do not overwrite an existing installation or reuse old shader caches. Check `user.ps1` so it does not override the new `4/4/40` MeshEmu profile. Previous releases ([v16.9](https://github.com/kazin1898/Larp-Navi/releases/tag/v16.9), [v16.7](https://github.com/kazin1898/Larp-Navi/releases/tag/v16.7)) remain available for rollback.

### Manual `user.env` Example (8 GB RDNA 1)

```ini
LARP_PIPELINE_NO_HOLD=1
LARP_PIPELINE_WAIT_MS=4
LARP_PRELOAD_THREADS=6
LARP_LASTING_LIVE_WAIT_MS=16
LARP_CULL_FIRST=1
LARP_MESH_FAST=1
LARP_MESH_FAST_AMD=1
LARP_MESH_EMU_SYNC=precise
LARP_MESH_EMU_MB=4
LARP_MESH_COMPACT_MB=4
LARP_MESH_EMU_RING=40
LARP_MESH_ROOT_DELTA=1
LARP_OPT_SKIP_UNTOUCHED_LISTS=0
LARP_EMPTY_WALKS=1
LARP_AMBIENT_HYBRID=0
LARP_AMBIENT_SHADE=0
LARP_AMBIENT_CHROMA_SCRUB=1
LARP_PAGER_BACKOFF=1
LARP_SUBRENDER_WORKERS=5
LARP_ASYNC_COMPUTE=1
LARP_BARRIER_MERGE=1
LARP_SHADOW_SLABS=1
LARP_COMPACT_TEXTURES=1
LARP_SHED_DXIL=1
LARP_STREAM_NATIVE_POOL=1
LARP_RDNA_FLOAT=1
LARP_F16_HW_CVT=1
LARP_COHERENT_VIEWS=smart
LARP_XESS_SANITIZE=1
LARP_RESOLUTION=1920x1080
LARP_UPSCALER=xess
LARP_UPSCALER_SCALE=performance
```

Additional documentation in `docs/`:
- [Setup, Quick Start & Save Migration](docs/setup-and-quickstart.md)
- [Troubleshooting, Exit Codes & Crash Offsets](docs/troubleshooting-and-crashes.md)
- [Controls, Mouse & Keyboard, DualSense & Mods](docs/controls-and-input.md)
- [Frame Generation](docs/frame-generation.md)
- [CLI & Environment Variables Reference](docs/environment-variables.md)
- [Community FAQ](docs/faq.md)

---

## Building from Source

See [BUILD.en.md](BUILD.en.md) for prerequisites, offline/online runtime builds, and launcher oracle tests.

---

## Support the Project

**Larp-Navi** is made purely for fun with no obligations or commitments — it started as a private build for my own GPU and ended up growing far beyond what I expected. If it helped you on your AMD RDNA 1 GPU and you'd like to leave a completely optional tip, thank you so much to everyone for the support:

[![Support on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/kazin1898)

---

## Credits & License

See **[CREDITS.md](CREDITS.md)** for full attribution across LarpCity, `larp-nomesh-patch`, `LumeGX-RDNA1`, `larp-more-better`, `PengVIn-for-RDNA1`, `victory-rx580`, `Aura`, `Vodka`, and all upstream contributors.

Licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE).
