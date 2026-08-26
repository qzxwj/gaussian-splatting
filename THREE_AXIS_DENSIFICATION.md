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

## Outputs

- `train_log.csv`: iteration, loss, L1, train-view PSNR, Gaussian count.
- `geometry_grouping_events.csv`: DBSCAN sizes, noise/core counts, adaptive
  spatial epsilon, and runtime.
- `three_axis_events.csv`: VCD/SPS/policy timing and group-budget decisions.
- `three_axis_dumps/iteration_*.npz`: milestone geometry IDs and decision
  signals for offline analysis.

DBSCAN thresholds live in `configs/grouping_config.yaml`. All SPS and budget
settings are command-line optimization parameters; `python train.py --help`
lists their defaults.
