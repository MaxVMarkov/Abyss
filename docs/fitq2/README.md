# FITQ 2.0 quants on Abyss (Ling-3.3-flash, experimental)

This fork (`MaxVMarkov/Abyss`) reads **FITQ 2.0** checkpoints of inclusionAI's **Ling-3.3-flash**
on the same fast path as its GGUF files: the sentence model, the 63 KDA + 9 MLA/CSA layers and
the 68 x 512 routed experts run through Abyss's Ling path, with the FITQ weights kept in their
packed form on the GPU, in the pinned RAM tier and on disk.

FITQ 2.0 is the rotated trellis format of the TensorFold project (Apache-2.0; the FITQ 2.0
specification is CC BY 4.0). The fork ports the dense and routed-expert codecs to Abyss's CUDA
and CPU lanes; the format and reference kernels are TensorFold's, the Abyss integration, CPU
lane and prompt kernel tuning are this fork's.

## The model that was tested

The only FITQ 2.0 checkpoint this fork has been run with is:

- **`BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw`**
  (<https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw>),
  snapshot `de9b009509b873cd9b6adf829a2f2c4d599c4897`, 142 safetensors shards, **171.82 GiB**
  (experts **160.27 GiB**).
- Dense part (4 bpw): 579 `fq4` matrices, 42 `plain8` matrices, plus exact F32/BF16 tensors
  (routers, norms, embeddings/head, MLA projections, Qwen3-ViT). The pack's `pack/` directory
  carries `dense.bin` (793 MiB), `fitq.txt` (4.7 MiB), `index.txt`, `native_experts.txt`,
  `slots/` and `tokenizer/`; the snapshot root carries `fitq-ling.gguf` (3.9 GiB, exact
  BF16/F32 tensors including 334 Qwen3-ViT vision tensors).
- Routed experts: layers 4..71, 512 experts a layer (34,816 experts), all code 7 (`fq2p5`,
  2.5 bpw), rotations 128 in / 128 out, blob 4,942,656 bytes (4.71 MiB) in the
  `[gate | up | down]` layout, each part `[weights | s_row | out_signs]` 16-byte aligned.
- No MTP/NextN weights: `config.json` has `num_nextn_predict_layers = 0` and neither
  `pack/index.txt` nor `pack/fitq.txt` has `blk.72` / nextn entries. There is no learned
  drafter in this checkpoint; the separate official `inclusionAI/Ling-3.3-flash-dspark`
  checkpoint can be loaded with `STRATA_LING_DSPARK=<dir>` (experimental, opt-in; below).
  Adaptive n-gram/copy drafts still work by default.

Tested on 31.12.2026 on an **RTX 5090 32 GB** (sm_120a), i9-14900K (AVX2 + AVX-VNNI, no
AVX-512), 183.7 GiB RAM, CUDA 13.4, context 262,144 tokens, engine fork `2793eccd`
(`v1.3.330-65-g2793eccd`; the base decode/prefill numbers were measured on `2a41f150`,
copy drafting was added in `9b1c770f`, the opt-in DSpark drafter in `7285a526` and FITQ 2.0
drafter folders in `2793eccd`).

## What works

- **Dense FITQ 2.0:** `fq4` (code 7 dense decoder), `plain8` and exact BF16/F32 projections on
  the Ling path, including KDA/MLA/CSA, dense FFN layers 0..3, shared experts, router/indexer
  and embeddings; `kTypeFITQ = 201` in the Abyss weight slot (`src/kernels/cuda/ling_fitq2_dense.cu`,
  `include/strata/kernels/ling_fitq2_dense.hpp`).
- **Routed experts in the MoE tiers:** VRAM slots, pinned RAM tier and disk streaming; CUDA
  decode kernels (`fitq_moe_gu_kernel`, `fitq_moe_dn_kernel`, SwiGLU limits, input/output
  rotations, BF16-rounded weighted combine + shared expert).
- **CPU lane:** AVX-VNNI (`vpdpbusd`) int8 activation dots with an AVX2 code-7 decoder for
  RAM-tier experts (`src/kernels/cpu/fitq_cpu.cpp`); enabled automatically on a CPU with
  AVX-VNNI when the layer is uniform code 7 / rot 128. On the tested host one expert costs
  ~0.24 ms on the CPU against ~0.17-0.21 ms over PCIe, and the adaptive split sends roughly
  2-4 of the 8 RAM-tier experts a route to the CPU.
- **Prompt path:** grouped BF16 MMA over the expert rows in `glm_prefill.cu` (`run_set_fitq` ->
  `fitq::prompt_expert`), with the rows split across blocks (`m_chunk = 32` by default;
  `STRATA_FITQ_PROMPT_M` overrides with 16, 32, 64 or 128).
- **Speculative n-gram/copy drafts (`9b1c770f`):** enabled for Ling, including this FITQ pack:
  adaptive repeat/continuation windows draft up to 5 tokens (6 columns, so the FITQ dense verify
  rows stay on the exact stage-1 path). Verify runs on the token path: Ling CSA layers replay
  `fast_ling_csa` column by column instead of the prompt mixer. With the decode CPU lane off
  the greedy answer is bit-for-bit the same with and without drafts (367-token copy and
  193-token prose); see the copy-draft measurement below.
- **Official DSpark drafter (`7285a526`, `2793eccd`, experimental, opt-in):**
  `STRATA_LING_DSPARK=<dir>` loads either the official BF16 `inclusionAI/Ling-3.3-flash-dspark`
  checkpoint (rev `75169994ab632375fed7c84011b090390ab04abc`, `draft_model.safetensors`
  12,857,353,806 B; dense BF16 + Q8_0 routed experts, 6.77 GB VRAM) or a FITQ 2.0 drafter
  folder (`fitq_manifest.json` + `model.safetensors`, 1179 linear matrices `fq4` or `fq2p5`
  plus 25 exact; `2793eccd`): `fq4` takes 3.27 GiB VRAM, `fq2p5` 2.15 GiB. It has 3 layers of
  bidirectional SWA-2048 absorbed MLA, 128 experts top-4 plus a shared expert, block 5, taps
  [55, 63, 71], rank-256 Markov and confidence heads. Taps come from the token, verify and
  prompt paths, and every proposed window is verified by the target. See the DSpark
  measurements below; greedy output with the CPU lane off equals the no-drafter run
  (193-token prose).
- **Vision:** works on demand through `abyss-vision`, using the standard
  `mmproj-Ling-3.3-flash-F16.gguf` from the IQ2_M snapshot (`"prep": "ling3vl"`, on-demand
  VRAM lending). `fitq-ling.gguf` holds the exact BF16 vision tensors, but it is not an mmproj
  file (no `clip.projector_type` / `clip.vision.*` metadata, and `ling3vl` reads F16 weights).
  A 900x220 PNG "QODER 7 * 6 = 42" was transcribed exactly in 4.6-5.0 s; `/health` reports
  `images: true`.
- **No new engine flags:** the pack is selected with the existing `--glm-pack <snapshot>/pack`
  argument (dense rows are read from `pack/fitq.txt`, experts from the safetensors files).

## Measured on the tested model

Host: RTX 5090 + 183.7 GiB RAM, port 8097, `--max-context 262144 --prefill auto`, vision
enabled on demand, `STRATA_GLM_RAM_GB=176`, `STRATA_GLM_RAM_RESIDENT=1`,
`STRATA_GLM_POOL_GB=18.0`, `STRATA_GLM_PIN_PIECE_MB=1024`, `STRATA_GLM_SLOTS=2`,
`STRATA_GLM_RESERVE_MB=1024`.

| Metric | This FITQ 2.0 checkpoint | Xylolabs IQ2_M (same host/port) |
| --- | ---: | ---: |
| Expert residency | VRAM pool 19.09 GiB / 4,148 slots (61/layer) + pinned RAM 157.87 GiB / 34,288 slots; **all 34,816 experts in VRAM or pinned RAM**, `disk evictions are OFF` | RAM tier 155.99 GiB, `POOL_GB=10.0` |
| Disk reads | `disk 0.00 reads/tok` (also after 32K prompt + vision) | `disk 0.00 reads/tok` |
| Decode, 512-token context (ABBA median) | **34.84 tok/s** | 32.30 tok/s |
| Decode, 2K-token context (ABBA median) | **20.09 tok/s** | 22.63 tok/s |
| Decode, 9 quality probes median | 22.7 tok/s (range 19.3-39.4) | 25.4 tok/s |
| Prefill 4K / 16K / 32K (wall tok/s, split-M) | **651 / 1143 / 1268** | 1016 / 2055 / 2297 |
| Quality probes | **8/9**, same as IQ2_M; both miss only the formal `fibo_code` check (the check requires the literal `6765`, the model writes `print(fib(20))`) | 8/9 |
| Vision probe | 900x220 text image: exact transcription, 4.6-5.0 s | works |

**Copy drafts (`9b1c770f`, 2026-12-31).** A 397-token prompt asking to repeat 20 lines verbatim
generated 367 tokens: **14.7 s = 25.0 tok/s** with drafts against **16.9 s = 21.7 tok/s**
without (`STRATA_DS4_SPEC=0 STRATA_Q35_COPY_K=0`), with 218 of 225 drafts accepted (96.9%).
The greedy answer is identical with the CPU lane off (367-token copy and 193-token prose).
Math (`1788 * 42 + 999` -> `76095`) and normal prose stay coherent; prose decode is within
noise of the no-draft run (~17-18 tok/s).

**Experimental DSpark (`7285a526`, 2026-12-31).** On this 32 GB host the drafter takes
6.77 GB VRAM, so the target's VRAM pool had to shrink from `STRATA_GLM_POOL_GB=18.0`
(19.09 GiB) to `11.0` (12.21 GB, 39 slots/layer, RAM tier 161.00 GB, all 34,816 experts still
resident); `STRATA_GLM_PREFILL_MB=4096` was used. Drafts took 2.7-4.9 ms. With
`STRATA_DS4_DSPARK_THR=0.6`, 72-85% of drafts on kept windows were accepted (prose/sampled
68-80%, code 85%, 5.14 tokens/step on code, 2.0-2.6 on prose/sampled); with
`STRATA_DS4_DSPARK_THR=0.0` (all 5 drafts) 33-38% on prose/sampled and 83% on code (5.14-6.00
tokens/step). Overall throughput was neutral or slightly below the default pool-18 config:
same-pool-11 baseline ~15.8 tok/s prose against DSpark ~15.3-16.1; sampled ~16.4 against
~15.9-17.7; code ~11.4 against ~11.4-11.7; copy prompt 20.3 tok/s with DSpark + copy drafts
against 25.0 tok/s in the default pool-18 run. Window cost grows roughly linearly with columns
because each column fetches its own 8 routed experts from the pinned RAM tier over PCIe / the
CPU lane (~80% of decode time), so amortizing the ~12% dense weights does not offset the
extra draft columns. DSpark is opt-in and not enabled in the default slot config; copy drafts
remain the default. It is expected to pay where the target's routed experts are resident in
fast VRAM.

**FITQ 2.0 drafter quants (`2793eccd`, 2026-12-31).** Two quantized DSpark drafters were
tested with `STRATA_DS4_DSPARK_THR=0.6`, copy drafts off (`STRATA_Q35_COPY_K=0`,
`STRATA_DS4_DSPARK_NGRAM=0`), `STRATA_GLM_PREFILL_MB=4096`; target pool `STRATA_GLM_POOL_GB=14.0`
for fq4 and `16.0` for fq2p5:

- **`JC1DA/Ling-3.3-Flash-DSpark-FITQ2-fq4`** (rev `50bd809e...`, `model.safetensors`
  3,230,826,496 B, SHA-256 `d4e5d1fb252ff4ed40baf349a862bdfbc45fe9121acb41cca863c4fa01bb064c`,
  `fitq verify` PASS): 3.27 GiB VRAM; target pool 15.65 GB, 50 slots/layer, RAM tier
  157.56 GB. Drafts 5.8-6.9 ms; kept-window acceptance 76% prose, 70% sampled, 85% code;
  2.18 / 2.42 / 5.07 tokens per step. Probe wall: prose 16.11 tok/s (190 tokens), code 11.87
  (72), sampled 16.42 (400), math `76095`.
- **fq2p5**, built from the official BF16 drafter with Morrowmake/fitq 2.0.6 (1179 `fq2p5` +
  25 exact, `model.safetensors` 2,025,914,368 B, `fitq verify` PASS:
  `/mnt/nvme0n1p2/LLM/quant/Ling-3.3-Flash-DSpark-FITQ2-fq2p5`). The release quantizer accepts
  only plain8/fq6/fq5/fq4 for standalone drafters; fq2p5 was enabled in
  `fitq/convert/drafter.py` (the encoder itself supports `fq2p5:1x`). 2.15 GiB VRAM; target
  pool 16.90 GB, 54 slots/layer, RAM tier 156.31 GB. Drafts 6.9-7.9 ms; acceptance 68% prose,
  66% sampled, 84% code; 2.16 / 2.21 / 5.07 tokens per step. Probe wall: prose 15.56 tok/s
  (203 tokens), code 11.74 (72), sampled 16.88 (400), math `76095`.
- **Choice:** `fq4` is the better balance (higher acceptance, faster draft, 1.1 GiB more VRAM
  than fq2p5); `fq2p5` trades ~1.1 GiB VRAM (4 target slots/layer) for slightly lower
  acceptance and slower draft decode. Neither beats the default pool-18 copy-draft config
  (copy prompt 25.0 tok/s); copy drafts remain the default and DSpark stays opt-in.
  **Q4_K/NVFP4 drafters are not worth pursuing on this target:** they are the same 4-bit
  footprint as `fq4` (no VRAM win over fq4/fq2p5), have no native loader in the DSpark path,
  and would require extra conversion/kernels; FITQ fq4/fq2p5 already use the target's FITQ
  dense kernels.

**Applicability: which drafter gives a real result.** On the tested 32 GB FITQ host the
answer is the adaptive n-gram/copy draft path, not learned DSpark:

- **n-gram/copy drafts (default, `9b1c770f`):** real gain, zero extra weights or VRAM. A
  367-token verbatim copy ran **25.0 tok/s vs 21.7 tok/s** without drafts (+15%, 218/225
  drafts accepted = 96.9%), with greedy output identical to the no-draft run when the CPU
  lane is off. Ordinary prose stays within noise (~17-18 tok/s); the drafts only fire on
  repeated suffixes, so misses cost almost nothing.
- **DSpark (opt-in, `7285a526` / `2793eccd`):** technically works (BF16/Q8, `fq4` and
  `fq2p5` all load and reach 66-85% acceptance on kept windows at `THR=0.6`), but on this
  host it is neutral or slower in every measured workload. Decode spends ~80% of its time on
  RAM-tier expert fetches and only ~12% on dense weights, and each verify column fetches its
  own 8 routed experts over PCIe / the CPU lane, so a k-draft window costs about k+1 columns.
  Sizing the target pool around the drafter's 2.15-6.77 GiB also removes target expert slots.
  It should pay only where the target's routed experts are resident in fast VRAM (or on a
  much larger-VRAM host).
- **Quantized DSpark choice:** if DSpark is used, `fq4` is the better balance (76/70/85%
  acceptance, 5.8-6.9 ms drafts, 3.27 GiB VRAM); `fq2p5` saves 1.1 GiB (2.15 GiB) at slightly
  lower acceptance and slower draft decode. BF16/Q8 is for bring-up/comparison only. **Q4_K /
  NVFP4 are not worth pursuing:** same ~4-bit footprint as `fq4`, no native loader, and extra
  conversion/kernels.
- **Recommendation:** keep the default pool-18 config with copy drafts enabled; leave
  `STRATA_LING_DSPARK` unset on 32 GB FITQ hosts. If you do test DSpark, use `fq4` with
  `STRATA_DS4_DSPARK_THR=0.6` and compare it against a same-pool copy-draft baseline, not
  against the pool-18 baseline.

Notes on the numbers: the ABBA run used the engine before the split-M prompt patch
(`5556f4c`, pre-rebase); the split-M prompt patch (`2a41f150`) raised prefill to the values in
the table (from 424 / 527 / 548 tok/s for 4K / 16K / 32K). Decode and quality were unchanged
by that patch. No KL/perplexity number against llama.cpp or a float64 forward has been
measured for this FITQ pack; the 9-probe task set is the only quality comparison here.

## Limitations

- **Only uniform code-7 (`fq2p5`) experts with rot 128 are implemented.** The loader is
  fail-closed: a layer with another code, mixed codes, another rotation or a non-uniform blob
  layout is rejected. Dense FITQ codes other than those in this pack are covered by the
  dense stage-0 kernels but have not been run in a full model.
- **CUDA only** for FITQ kernels; the HIP build has stubs that return false (Ling itself runs
  on CUDA here). The CPU lane needs AVX-VNNI (without it the CPU lane stays off; the GPU path
  still works).
- **No MTP/NextN weights or learned drafter** in this checkpoint. The official DSpark
  drafter is available as an experimental opt-in (`STRATA_LING_DSPARK=<dir>`; BF16/Q8, FITQ 2.0
  fq4 and fq2p5 drafter folders; see above); on this 32 GB host it is neutral/slower than the
  default pool-18 config. Adaptive n-gram/copy drafts are enabled by default.
- **Prompt CPU share is off for FITQ.** Staged prompt experts are computed on the GPU (split-M
  MMA); the CPU lane is used by decode only.
- **No `setup-deepseek.sh --model` entry yet.** Use the prebuilt `pack/` from the checkpoint;
  the fork does not ship a FITQ packer in `tools/` (the packer used to build it lives with the
  port plan, not in this engine tree).
- Vision uses the IQ2_M F16 mmproj because `fitq-ling.gguf` is not an mmproj and its vision
  tensors are BF16; `abyss-vision`'s `ling3vl` path expects F16 weights and clip metadata.
- A `fitq-ling.gguf` is in the snapshot root for the exact tensors; it is not an mmproj and is
  not passed to the engine as `--glm-pack`.

## Running by hand

The fork's `serve/server.py` takes a JSON config with `--glm-pack`; the FITQ pack does not need
a setup step. A minimal text + vision config (put the real per-slot API key in `api_key`):

```json
{
  "exe": "/path/to/Abyss/build-linux/abyss",
  "args": ["--glm-pack", "/path/to/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw/snapshots/de9b009509b873cd9b6adf829a2f2c4d599c4897/pack",
           "--max-context", "262144", "--prefill", "auto"],
  "cwd": "/path/to/Abyss",
  "tokenizer": "/path/to/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw/snapshots/de9b009509b873cd9b6adf829a2f2c4d599c4897/pack/tokenizer",
  "model_name": "ling-3.3-flash-fitq2",
  "gpu": 0,
  "host": "0.0.0.0",
  "port": 8097,
  "env": {
    "STRATA_GLM_RAM_GB": "176",
    "STRATA_GLM_RAM_RESIDENT": "1",
    "STRATA_GLM_POOL_GB": "18.0",
    "STRATA_GLM_PIN_PIECE_MB": "1024",
    "STRATA_GLM_SLOTS": "2",
    "STRATA_GLM_RESERVE_MB": "1024"
  },
  "vision": {
    "exe": "/path/to/Abyss/build-linux/abyss-vision",
    "mmproj": "/path/to/Xylolabs--Ling-3.3-flash-GGUF/snapshots/<rev>/mmproj-Ling-3.3-flash-F16.gguf",
    "model": "/path/to/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw/snapshots/de9b009509b873cd9b6adf829a2f2c4d599c4897/fitq-ling.gguf",
    "gpu": true,
    "prep": "ling3vl"
  }
}
```

Start with `python serve/server.py --engine strata --config <file.json> --port 8097`, or run
`build-linux/abyss --glm-pack <snapshot>/pack --max-context 262144 --prefill auto` for a
text-only engine.

### Tunables

| Variable | Default | Meaning |
| --- | --- | --- |
| `STRATA_GLM_RAM_GB` | derived | RAM-tier budget (this pack uses 176 on the 184 GiB host: 157.87 GiB / 34,288 slots with resident mode) |
| `STRATA_GLM_RAM_RESIDENT` | off | `1`: every non-VRAM expert gets a RAM slot (+16 slack/layer), disk evictions are OFF; the engine verifies all experts are in VRAM or pinned RAM |
| `STRATA_FITQ_PROMPT_M` | 32 | rows per `fitq_prompt_mma_kernel` block (16, 32, 64 or 128); 32 measured fastest, 16 and 64 slower |
| `STRATA_GLM_CPU_LANE` | on | `0` disables the CPU lane (and its share of RAM experts) |
| `STRATA_GLM_PREFILL_CPU` | on | has no effect on FITQ layers (their prompt path is GPU MMA only) |

## Diagnostics

The engine logs at start:

```
fitq2 dense: 621 projections (fq4=579, plain8=42, exact=841)
glm pack: CUDA0 FITQ experts: 68 layers, 34816 experts, 4.71 MB a blob (160.27 GB)
```

`glm stat` reports `disk 0.00 reads/tok`, `vram hit`, `ram fetches`, `cpu lane .../tok` and
`prompt ... ms/tok` as for other MoE models. The tested slot kept `disk 0.00` in decode and
after a 32K prompt; `RAM-resident verified: all 34816 experts are in VRAM or pinned RAM`
confirms full residency.

## Source layout and attribution

- Format/table reader: `src/core/glm_fitq_table.hpp`, `include/strata/kernels/ling_fitq2_moe.hpp`.
- CUDA dense/decode/prompt kernels: `src/kernels/cuda/ling_fitq2_dense.cu`,
  `src/kernels/cuda/ling_fitq2_codes.cuh`, `include/strata/kernels/ling_fitq2_dense.hpp`.
- CPU lane: `src/kernels/cpu/fitq_cpu.cpp`, `include/strata/kernels/cpu/fitq_cpu.hpp`.
- Integration: `src/core/glm_model.cu` (pack loader), `src/core/glm_fast_path.cu` (MoE tiers,
  CPU lane), `src/core/glm_prefill.cu` (`run_set_fitq`).
- Attribution: TensorFold is Apache-2.0; the FITQ 2.0 specification is CC BY 4.0. The ported
  codec tables/kernels follow TensorFold's `ling_fitq2_*.cuh` and `ling_fitq2.zig`.
