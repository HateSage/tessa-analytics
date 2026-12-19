# Tessa-Analytics

A scientific scan-analysis agent that runs a complete segmentation,
landmark-detection, and measurement pipeline on synthetic 2D scan grids —
implemented from scratch in pure Python (standard library only, fully
offline, no API keys).

Independent prototype; not affiliated with any company of a similar name.

## What it does

1. **Synthetic scan generation** — a seeded 64×64 intensity grid with an
   embedded rotated, tapered bone-like rod (flared ends, textured bright
   interior), noisy background, and small bright artefacts. The exact
   ground-truth mask is known by construction.
2. **Segmentation** — Otsu's thresholding method implemented from scratch
   (histogram + between-class variance maximisation), followed by
   4-connectivity connected-components labelling (BFS) that keeps the
   largest component and discards artefact specks.
3. **Landmark detection** — topmost, bottommost, leftmost, and rightmost
   mask points, the centroid, and the principal axis from the covariance
   matrix of mask coordinates (closed-form 2×2 eigenvector).
4. **Measurements** — area in pixels and mm² (via pixel spacing), length
   and width in mm projected onto the principal and perpendicular axes,
   aspect ratio, and mean intensity inside vs. outside the mask.
5. **Automatic validation** — Dice coefficient against the known
   ground-truth mask, plus sanity checks: single dominant component, area
   within an expected range, elongated shape, strong inside/outside
   contrast, and Dice above 0.90.

## Run it

```bash
python3 app.py
python3 -m unittest discover tests -v
```

The demo generates a synthetic femur-like scan, prints an ASCII view of
the segmentation, the detected landmarks, measurements in millimetres,
the Dice score, and the pass/fail result of every sanity check.

## Scope and limitations

- **Synthetic data only.** The pipeline operates on generated 2D grids
  for research and education. It has no support for real CT, MRI, X-ray,
  or DICOM data.
- **Not a medical device.** Nothing here is suitable for diagnosis,
  treatment planning, or any clinical use.
- Segmentation assumes a bright structure on a dark background with a
  roughly bimodal intensity histogram; it will not handle overlapping
  structures, low-contrast boundaries, or 3D volumes.
- Measurements are only as meaningful as the supplied pixel spacing, and
  the principal-axis length/width are projection extents, not clinical
  anatomical measurements.
