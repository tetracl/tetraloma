# `tetraloma-defelement-verify`

Minimal standalone CLI bridge exposing `tetraloma-element` to [DefElement](https://defelement.org)'s
Python verification script (`verify.py`).

This crate lives outside the main `tetraloma` workspace (same isolation as `conformance/` and
`tools/env-check/`), has zero external dependencies beyond `tetraloma-dims`, `tetraloma-refcell`
and `tetraloma-element`, and is never published to crates.io.

## Installation

```sh
cargo install --locked --git https://github.com/tetracl/tetraloma tetraloma-defelement-verify
```

Or from a local checkout:

```sh
cargo install --locked --path tools/defelement-verify
```

## CLI contract

### `--version`

Prints the package version (matching `tetraloma-element`) followed by a newline.

### `entity-dofs`

```sh
tetraloma-defelement-verify entity-dofs \
  --family <Lagrange|N1curl|RaviartThomas> \
  --cell <interval|triangle|quadrilateral|tetrahedron|hexahedron|prism|pyramid> \
  --degree <p> \
  --variant <equispaced|gll|legendre>
```

Writes JSON `[[[...], ...], ...]` to stdout, giving `entity_dofs[dim][entity]` in DefElement
reference-cell numbering.

### `tabulate`

```sh
tetraloma-defelement-verify tabulate \
  --family <Lagrange|N1curl|RaviartThomas> \
  --cell <interval|triangle|quadrilateral|tetrahedron|hexahedron|prism|pyramid> \
  --degree <p> \
  --variant <equispaced|gll|legendre>
```

Reads points on stdin as whitespace-separated text:

```text
<n_points> <tdim>
<x_0> ... <x_{tdim-1}>
...
```

Writes tabulated basis values (`nderivs = 0`) to stdout in DefElement's
`[point][component][basis]` layout (transposed from `tetraloma-element`'s
`[point][basis][component]` layout):

```text
<n_points> <value_size> <dim>
<v_{0,0,0}> <v_{0,0,1}> ... <v_{0,value_size-1,dim-1}>
...
```

Each float is formatted with `{:.17e}` for exact IEEE-754 `f64` round-trip.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Unexpected I/O or element-construction error |
| `2` | Invalid command-line arguments or malformed stdin |
| `3` | Unsupported element key (`ElementError::Unsupported`) |
