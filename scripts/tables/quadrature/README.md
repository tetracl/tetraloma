# Symmetric simplex quadrature tables (M13, ADR-0081)

`generate.py` builds and verifies the committed symmetric positive-interior quadrature tables in
`tetraloma-refcell/tables/` from `OptimalDesignLab/SummationByParts.jl` (Worku, Hicken & Zingg,
commit `9d2a6e7aa8a34d18e568a60052870307ac9d6321`, MIT "Expat" License). It uses only the Python 3
standard library.

```sh
python3 scripts/tables/quadrature/generate.py --check
python3 scripts/tables/quadrature/generate.py --from-dir /path/to/SummationByParts.jl
python3 scripts/tables/quadrature/generate.py
```

## Files in `tetraloma-refcell/tables/`

- `LICENSE-SummationByParts.md`: verbatim MIT "Expat" licence and copyright notice from upstream
  `LICENSE.md`, packaged with `tetraloma-refcell`.
- `triangle.dat` and `tetrahedron.dat`: compact, line-based plain-text symmetry-orbit tables for
  degrees `1..=30`, parseable with zero crate dependencies in `tetraloma-refcell`.
  - Lines starting with `#` and blank lines are comments/separators.
  - Each degree block begins with `degree <d>` in ascending order `1..=30`, followed by one orbit
    per line:
    - Triangle (`triangle.dat`):
      - `S1 <w>` — 1 point: `(1/3, 1/3, 1/3)`
      - `S21 <a> <w>` — 3 points: permutations of `(a, a, 1 - 2a)`
      - `S111 <a> <b> <w>` — 6 points: permutations of `(a, b, 1 - a - b)`
    - Tetrahedron (`tetrahedron.dat`):
      - `S1 <w>` — 1 point: `(1/4, 1/4, 1/4, 1/4)`
      - `S31 <a> <w>` — 4 points: permutations of `(a, a, a, 1 - 3a)`
      - `S22 <a> <w>` — 6 points: permutations of `(a, a, 1/2 - a, 1/2 - a)`
      - `S211 <a> <b> <w>` — 12 points: permutations of `(a, a, b, 1 - 2a - b)`
      - `S1111 <a> <b> <c> <w>` — 24 points: permutations of `(a, b, c, 1 - a - b - c)`
  - Weights are per-point weights normalised to unit simplex volume (`sum(orbit_size * w) == 1.0`);
    consumers multiply by the reference cell volume (`1/2` on triangles, `1/6` on tetrahedra).
- `sources.json`: JSON object keyed by each data table filename (`"triangle.dat"`,
  `"tetrahedron.dat"`), recording `source`, `commit`, `upstream_path`, `degrees`, SPDX `licence`,
  `license_file`, `citation`, and lowercase hex `sha256`.

## Verification

`--check` runs offline (Python stdlib only) and verifies:

- `tetraloma-refcell/tables/` contains the exact data files listed in `sources.json` (ignoring
  `sources.json` and `LICENSE-*.md`);
- every metadata entry has a valid MIT/Apache-2.0-compatible SPDX licence, an existing non-empty
  notice file in `tables/`, and an exact SHA-256 match against the table bytes on disk;
- every table covers degrees `1..=30` without gaps or duplicates, every barycentric coordinate lies
  strictly in `(0, 1)`, every weight is strictly positive, orbit weights sum to `1.0` within
  `1e-14`, and degrees `4..=30` have strictly fewer points than the collapsed Gauss rule.
