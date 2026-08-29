# Repository cleanup report

Date: 2026-08-29

## Retained method

The repository now exposes one end-to-end paper pipeline:

`three-axis densification + RRGS2 quality20 + causal color + rr_context V3 causal geometry`

Training runs from iteration 0 through 30,000 and produces the final RRGS2
bitstream, decoded explicit 3DGS model, and decoded reconstruction metrics.

## Retained experiment runs

- `outputs/tandt_train_rrgs2_v3_causal_gpu1_20260829_080710`
- `outputs/tandt_truck_rrgs2_v3_causal_gpu2_20260829_080710`
- `outputs/blending_playroom_rrgs2_v3_causal_gpu3_20260829_080710`
- `outputs/blending_drjohnson_rrgs2_v3_causal_gpu6_20260829_080710`

Each directory is retained in full, including checkpoints, PLY files, QAT
state, probes, renders, metrics, logs, and TensorBoard data. Artifact sizes,
metrics, and bitstream SHA-256 values are in `final_four_scene.json`.

The corresponding four-scene launch manifest and outer logs are also retained.

## Preserved figures

`results/` was explicitly excluded from cleanup. It remains 77 MB with 31
files. Its aggregate path-and-content checksum was unchanged before and after
cleanup:

`cc979d6964653947dd9a8fc9bf51f955a7774bd7e9eb156f76e7df6d17055bbd`

## Removed material

Seventeen historical output directories were permanently removed: obsolete
three-axis-only runs, CGC/cluster appearance experiments, causal RD scans, and
intermediate 20 MB RRGS2 variants. Historical launch/evaluation logs and stale
PID files were also removed. `outputs/` decreased from 84 GB to 31 GB, freeing
approximately 53 GB.

Legacy RRGS1/RRGS3/CGC entry points, ablation launchers, validators, tests, and
codec modules were removed. The small integer-stream and geometry-order pieces
needed by the final method were extracted into RRGS2-specific modules.

## Verification

- All retained Python modules compile.
- All retained shell launchers pass `bash -n`.
- All retained tests pass.
- Rebuilding the latest `train` V3 geometry state reproduces the exact 775,343
  element order, leaf lengths, per-axis predictors, and candidate byte scores.
- All four bitstreams pass container/payload checksum inspection.
- All four QAT states load as `quality20 + causal + rr_context_v3_causal`.
- All four checkpoints load at iteration 30,000 and have empty legacy state
  slots.
- A fresh full decode of the `train` bitstream exactly matches its saved
  decoded PLY SHA-256. The remaining three repeated full decodes were skipped
  at the user's request after their bitstreams, QAT states, and checkpoints
  had already passed validation.
