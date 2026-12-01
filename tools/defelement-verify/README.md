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

### `--version` / `-V`

Prints the package version (matching root `[workspace.package].version`) followed by a newline.
Rejects extra arguments with exit code `2`.

### `--help` / `-h`

Prints usage information and exits `0`. Rejects extra arguments with exit code `2`.

### Degree convention

`--degree <p>` uses `tetraloma-element`'s polyset-superdegree convention (`docs/design.md`, §26):
`1` is the lowest-order continuous `Lagrange`, `N1curl` (including RTCE on quadrilaterals and NCE
on hexahedra) and `RaviartThomas` (including RTCF on quadrilaterals and NCF on hexahedra) element,
and `0` is the lowest-order discontinuous `Lagrange` element. (In DefElement `.def` files,
`nedelec1` and `raviart-thomas` therefore use `DEGREEMAP=k+1`.)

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
