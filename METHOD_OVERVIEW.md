# End-to-end compressed Gaussian scene pipeline

The retained method trains and compresses an explicit 3DGS scene in one
0--30,000 iteration run.

1. `densification/multi_cue_budgeted_densification.py` combines multi-view
   rendering error, spatial grouping, and spatio-spectral importance under a
   per-group growth budget while topology is changing.
2. Topology freezes at iteration 15,000.
3. `compression/causal_geometry_residuals.py` freezes a representative/member
   order and applies causal residual quantization to XYZ and scale.
4. `compression/causal_sh_residuals.py` applies the same causal structure to
   degree-3 SH appearance coefficients with learned residual VQ.
5. Quantization-aware training starts at 15,001. The rate term starts at 23,001
   and reaches full weight at 26,000.
6. At 30,000, training writes `compression_state.pt`, encodes
   `bitstreams/scene.crgs`, decodes a standard explicit 3DGS PLY, renders it,
   and writes `compression_eval.json`.

The public path has no codec profile, color mode, or refinement-mode switch.
CRGS1 (`CompressedRadianceGaussianScene`, version 1) always means causal
geometry residuals plus causal SH residuals.

## Run one scene

```bash
GPU_ID=0 DATA_DIR=/path/to/scene bash scripts/run_end_to_end_scene.sh
```

The launcher saves only iteration 30,000 and checkpoint 30,000. Real-rate
probes are disabled unless `--compression_probe_iterations` is explicitly set.

## Run four evaluation scenes

```bash
bash scripts/run_four_scene_evaluation.sh
```

## Standalone bitstream tools

Encoding requires the learned state produced by training:

```bash
python compress.py -m outputs/my_run -o outputs/my_run/bitstreams/scene.crgs
python inspect_bitstream.py -i outputs/my_run/bitstreams/scene.crgs
python decompress.py -i outputs/my_run/bitstreams/scene.crgs -m outputs/my_run/decoded
```

Historical experiment artifacts listed in `experiments/final_four_scene.json`
and all paper figures under `results/` are intentionally preserved. They are
not part of the current runtime API.
