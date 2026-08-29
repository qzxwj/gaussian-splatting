# Retained method and repository scope

The runtime contains one end-to-end method: multi-cue budgeted densification,
causal geometry residuals, and causal SH residuals. `train.py` produces both an
explicit iteration-30,000 PLY and a self-contained CRGS1 scene stream.

`compress.py` requires `compression_state.pt`; it does not fit a model offline.
`decompress.py` and `inspect_bitstream.py` accept only CRGS1 version 1.

The four completed evaluation runs are recorded in
`experiments/final_four_scene.json`. Their artifacts and everything under
`results/` remain preserved for paper reproducibility, even though historical
runtime variants have been removed.
