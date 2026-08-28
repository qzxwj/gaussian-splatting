# Three-axis densification

This branch keeps the original 3D Gaussian Splatting training path and adds one
optional densification policy built from three signals:

- **VCD** recalls Gaussians whose projected footprints repeatedly overlap
  high-error pixels in multiple views.
- **DBSCAN** groups the full Gaussian cloud by position, principal direction,
  and DC color. Every DBSCAN noise point receives a singleton geometry group.
- **SPS** measures spatial and frequency-domain contribution. In crowded groups
  dominated by low-SPS active members, only a bounded number may densify.

## Schedule

With the default 30,000-step configuration:

- Ordinary clone/split/prune events run every 100 steps before step 15,000.
- Full-cloud DBSCAN runs at 3,000, 6,000, 9,000, and 12,000.
- SPS group-budget decisions run every 1,000 steps starting at 3,000.
- One final full-cloud DBSCAN assignment is stored at step 15,000.
- No structural change occurs after step 15,000; only Gaussian parameters are
  optimized through step 30,000.

DBSCAN noise singletons are never restricted by the group budget. Newly cloned
or split Gaussians inherit their parent's geometry group until the next regroup.

## Run Tanks & Temples `train`

```bash
GPU_ID=6 DATA_DIR=/home/lsh/Data/xwj/data/tandt/train \
  bash scripts/run_three_axis_tandt.sh
```

The launcher enables `--three_axis_densify`; omitting that flag runs the
standard baseline densification path.

Set `FOUR_STATE=1` to additionally enable the structure-aware policy:

```bash
FOUR_STATE=1 GPU_ID=6 DATA_DIR=/path/to/scene \
  bash scripts/run_three_axis_scene.sh
```

This classifies visibility-refined geometry groups by two independent axes:
footprint-normalized reconstruction error and counterfactually verified
replaceability. Under-represented groups may grow, misallocated groups recycle
verified redundant members without increasing their point count, reasonable
groups remain unchanged, and low-error redundant groups are conservatively
pruned. DBSCAN groups are bounded to prevent density-connected giant groups.

Set `RR_QAT=1` to freeze a bounded Representative--Residual layout when
densification ends and train the remaining iterations through the codec proxy:

```bash
FOUR_STATE=1 RR_QAT=1 GPU_ID=6 DATA_DIR=/path/to/scene \
  bash scripts/run_three_axis_scene.sh
```

RRGS3 is the default QAT path. Roots remain a high-quality explicit dependency
backbone. Representatives and members encode local-position, log-scale,
quaternion-tangent, DC, and three SH-block residuals from their already decoded
parent. Position uses per-supergroup/per-leaf normalized FP16 residuals; the
remaining attributes use learned ECVQs. QAT blends from full precision to the
hard proxy over iterations 15,001--16,000. Rate starts at 20,001 and warms to
full strength over 2,000 steps; destructive Gaussian, SH, and group masks stay
frozen until 22,001. Entropy-constrained assignment starts at 20,001. Indices
refresh every ten iterations and dead
codewords are reactivated every 1,000 iterations before the entropy-constrained
phase. Four-state labels are propagated through clone/split/prune and weight the
mask loss as underrepresented=0, misallocated=1, reasonable=0.5, redundant=2.
From iteration 18,000 through 27,000, RRGS3 refreshes leaf representatives and
supergroup roots every 3,000 steps using the current ECVQ rate--distortion
cost. A four-view counterfactual guard rolls back a topology event if proxy
quality regresses beyond the configured tolerance. Non-root leaves have a
learned group gate; root leaves can only disappear through their supergroup
gate, so a retained node never has a deleted parent.

The active RRGS3 objective is `L_render + w_qat L_vq + w_rate L_rate`, adding
`0.0005 L_gs_mask + 0.005 L_sh_mask + 0.0001 L_group_mask` only in the mask
phase. Important controls include `--rr_qat_warmup`, `--rr_rate_from_iter`,
`--rr_rate_warmup`, `--rr_mask_from_iter`, `--rr_v3_rate_weight`,
`--rr_geometry_codebook_size`, and `--rr_sh_mask_lambda`. Before the first QAT
step, four fixed views compare FP32 and the hard proxy; training stops and writes
`rr_qat_transition.json` if the mean PSNR drop exceeds
`--rr_qat_max_initial_psnr_drop` (1 dB by default). `--rr_codec paper` retains
RRGS2 for ablations.
The launcher accepts `RR_PRESET=quality|balanced|aggressive`. Pass
`--skip_codec` to train without the encode-decode-eval finale, for example
when debugging the QAT loop itself.

## Representative--Residual codec

RRGS3 is the default final codec. It forms a deterministic three-level hierarchy
of actual Gaussians (root, representative, member), codes child geometry in the
decoded parent's local frame, stores bounded child XYZ as FP16, shrinks the
remaining learned FP16 codebooks to used entries, and entropy-codes learned
indices plus Gaussian/SH masks with bundled 16-bit rANS. Root geometry remains
FP32 and opacity uses a learned-range uint8 stream. The
decoder produces the ordinary explicit 3DGS PLY layout and does not require a
neural renderer or anchor representation.

With `--rr_qat`, `train.py` finishes like HAC: it encodes the last saved PLY
to `bitstreams/model.rrgs`, decodes into `decoded/`, renders the test split
from that explicit model, and writes PSNR/SSIM/LPIPS. The last in-loop
training report at step 30,000 is skipped so the official test number is not
the STE proxy. Paper tables should use the training-end log and
`codec_eval.json` (`bitstream_bytes`, MB, bits per Gaussian, decoded metrics).
The float `point_cloud/iteration_*/point_cloud.ply` is a training checkpoint
and is not the reported size. `--rr_codec rrgs3` writes RRGS3, `paper` writes
RRGS2, and `legacy` writes RRGS1. `rd_search.py` remains a post-hoc three-preset scan and is not
part of the default finale.

Standalone encode, inspect, and decode remain available:

```bash
conda run --no-capture-output -n change_splatting \
  python compress.py -m outputs/my_run -o outputs/my_run/bitstreams/model.rrgs
conda run --no-capture-output -n change_splatting \
  python inspect_bitstream.py -i outputs/my_run/bitstreams/model.rrgs
conda run --no-capture-output -n change_splatting \
  python decompress.py -i outputs/my_run/bitstreams/model.rrgs -m outputs/my_run/decoded
conda run --no-capture-output -n change_splatting \
  python render.py -m outputs/my_run/decoded -s /path/to/scene --eval
```

`compress.py` defaults to RRGS3 and requires the self-contained training state
stored in `rr_v3_state.pt`. RRGS2 can still use `rr_paper_state.pt`; without
that RRGS2 state it fits the transform and codebooks
offline. `--preset quality|balanced|aggressive` selects an RD point; `--format
rrgs1` keeps the earlier DEFLATE codec for ablations. Use `--no_qat_state` to
fit a different preset offline when a QAT state is present. The pure-Python
rANS path is always available. Build the faster optional C++ backend inside
the same environment with:

```bash
cd extensions/rrans
conda run --no-capture-output -n change_splatting python setup.py build_ext --inplace
```

For an actual-rate search under the default 0.2 dB PSNR budget, after training:

```bash
python rd_search.py -m outputs/my_run -s /path/to/scene \
  -o outputs/my_run/rd_search --max_psnr_drop 0.2
```

Every payload, escape tail, codebook, entropy-model weight, JSON header, and
container byte is included in `bitstream_bytes`; `inspect_bitstream.py` reports
the allocation and bits per retained Gaussian. The stream also embeds
`cfg_args` and learned exposure metadata when present, so the decoder
reconstructs a directly renderable model directory.

## Outputs

- `train_log.csv`: iteration, loss, L1, train-view PSNR, Gaussian count, and
  QAT rate/lambda when active.
- `rr_quantization.json`: frozen QAT/codec quantization configuration.
- `rr_qat_transition.json`: fixed-view FP32-versus-hard-proxy acceptance gate.
- `rr_qat_diagnostics.csv`: photometric/VQ/rate/mask losses, every VQ stream,
  QAT strength, active structure, and world-coordinate XYZ RMSE per step.
- `rr_paper_state.pt`: learned KLT/RVQ/context/keep-gate export state.
- `bitstreams/model.rrgs`: official compressed size after `--rr_qat` training.
- `decoded/point_cloud/iteration_*/point_cloud.ply`: bitstream reconstruction,
  with restored `cfg_args` and `exposure.json`.
- `test/ours_*/renders` and `gt`: test views rendered from the decoded model.
- `results.json` and `per_view.json`: decoded-test PSNR, SSIM, and LPIPS.
- `codec_eval.json`: `bitstream_bytes`, MB, bits per Gaussian, retained and
  pruned counts, preset, `qat_state_used`, and the decoded metrics.
- `geometry_grouping_events.csv`: DBSCAN sizes, noise/core counts, adaptive
  spatial epsilon, and runtime.
- `three_axis_events.csv`: VCD/SPS/policy timing and group-budget decisions.
- `three_axis_dumps/iteration_*.npz`: milestone geometry IDs and decision
  signals for offline analysis.

DBSCAN thresholds live in `configs/grouping_config.yaml`. All SPS and budget
settings are command-line optimization parameters; `python train.py --help`
lists their defaults.
