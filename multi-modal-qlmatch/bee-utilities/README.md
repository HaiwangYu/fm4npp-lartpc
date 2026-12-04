# bee-utilities: Wire-Cell vs FM in the BEE event display (fm4npp-lartpc #17)

One BEE event folder per event holds Wire-Cell's charge and light and the FM result, so the two can be compared directly.
The Wire-Cell content comes from the same step-1 qlmatching files (`<pair>.qlpctree.tar.gz`, WCT 0.38.0) our
sbnd-h5maker 0.6 HDF5 was made from.

## Steps

| step | tool | where | input | output |
|---|---|---|---|---|
| 1. FM scores | `fm_infer.py` | GPU node, `QLFM_DETECTOR=sbnd`, pimm venv for P3/R1rw | a finished run (e.g. R1rw), a qlfm cache, an event list | `<run>_<subrun>_<event>.npz`: per-hit p(ν) in hit_table order, event score |
| 2. FM → BEE | `fm2bee.py` | CPU | the 0.6 HDF5, step-1 output | `<rse>/fm.json`, `fm-nu.json`, `fm-summary.json` |
| 3. Wire-Cell → BEE | (pending, with prod_aurora) | Aurora or Polaris | `<pair>.qlpctree.tar.gz` | BEE event folder with Wire-Cell charge and light |
| 4. merge | (pending) | CPU | steps 2 and 3 | one BEE zip, FM files added to the Wire-Cell event folders |

## FM points (`fm2bee.py`)
- **Blob score:** the FM ν probability of the blob's hits, weighted by hit charge × hit–blob weight (`wc_hit_blob_table`).
- **Points:** `npoints` per blob (Wire-Cell's own count, at least 1).
  - x: uniform across the blob's slice span (4 ticks per slice × `drift_cm_per_tick`) around `center_x` (`--x t0cor`: `center_x_t0cor`).
  - y, z: uniform inside the intersection of the blob's three wire strips (rejection sampling).
- **Wire index:** from `sbnd-h5maker/sbnd_detector.json`. TPC 0 is used as computed; TPC 1 is reversed (`n_wires − 1 − index`). This puts 97–100% of blob centres inside their own `u/v/w_wire_index_min/max` (half-open, LArSoft numbering).
- **`fm.json`:** every point, `cluster_id` = 1 (FM ν, blob score ≥ 0.5) or 0 (cosmic), `q` = blob charge / npoints, plus per-point `fm_score` and `wc_cluster_id`.
- **`fm-nu.json`:** only the ν points.

## Events (#17)
`LArTPC_FM/yuhw/fm4npp-lartpc-data/bee/requests/events.tsv`:
- the 40 R1rw display events (`p3/displays_r1rw`);
- the 67 selected data events (Lynn's 48 νe CC + 19 NC sideband).
