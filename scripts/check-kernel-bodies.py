#!/usr/bin/env python3
"""Checks that no `#[cube]` item outside tests differs from a base commit (docs/plans/M26.md, A5).

Usage: scripts/check-kernel-bodies.py [--base REV] [--head REV] [--self-test]
  --base REV    default 1cd189e, the commit of M25's gate
  --head REV    default the working tree, new files included
  --self-test   check the comparison itself on small sources, offline

An item is what an attribute `#[cube]` or `#[cube(...)]` stands on, with that attribute. Items are
matched by crate and name, so a move inside a crate is no difference. Comments, line breaks,
trailing commas, `#[allow]`, `#[expect]` and `#[doc]` do not count. Left out are the directories and
files named `tests`, modules under `#[cfg(test)]` and `gpu_tests! { ... }`.

REMOVED lists the kernels that only the CubeCL CPU runtime ran, which M26 removed with it. Every
other difference fails, and so does a listed kernel that is still there. Exit status: 0 without a
difference, 1 with one, 2 for a usage error.
"""

import argparse
import io
import pathlib
import re
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "1cd189e"
REMOVED = {
    ("tetraloma-device", "sort_digits_blocks_kernel"),
    ("tetraloma-device", "scatter_blocks_kernel"),
}

TOKEN = re.compile(
    r"""(?P<skip>\s+|//[^\n]*)
      | (?P<block>/\*)
      | (?P<raw>b?r(?P<hashes>\#*)")
      | (?P<text>b?"(?:[^"\\]|\\.)*"|b?'(?:[^'\\]|\\(?:x..|u\{[^}]*\}|.))'|'\w+|\w+)
      | (?P<punct>.)""",
    re.X | re.S,
)
OPEN, CLOSE = "([{", ")]}"


def tokens(source):
    """The tokens of Rust source, without comments."""
    out, at = [], 0
    while at < len(source):
        m = TOKEN.match(source, at)
        at = m.end()
        if m["block"]:
            depth = 1
            while depth:
                edge = re.compile(r"/\*|\*/").search(source, at)
                depth += 1 if edge[0] == "/*" else -1
                at = edge.end()
        elif m["raw"]:
            end = source.index('"' + m["hashes"], at) + 1 + len(m["hashes"])
            out.append(source[m.start() : end])
            at = end
        elif not m["skip"]:
            out.append(m[0])
    return out


def closing(toks, at):
    """The index of the delimiter that closes the one at `at`."""
    depth = 0
    for i in range(at, len(toks)):
        depth += (toks[i] in OPEN) - (toks[i] in CLOSE)
        if depth == 0:
            return i
    raise ValueError("unbalanced delimiters")


def item_end(toks, at):
    """The index after the item at `at`: its body in braces, or its semicolon."""
    while toks[at] not in ("{", ";"):
        at = closing(toks, at) + 1 if toks[at] in "([" else at + 1
    return closing(toks, at) + 1 if toks[at] == "{" else at + 1


def items(source):
    """(name, text) of every `#[cube]` item outside tests."""
    toks, out, at = tokens(source), [], 0
    while at < len(toks):
        if toks[at : at + 3] == ["gpu_tests", "!", "{"]:
            at = closing(toks, at + 2) + 1
            continue
        if toks[at : at + 2] != ["#", "["]:
            at += 1
            continue
        attributes = []
        while toks[at : at + 2] == ["#", "["]:
            end = closing(toks, at + 1) + 1
            attributes.append(toks[at:end])
            at = end
        if ["#", "[", "cfg", "(", "test", ")", "]"] in attributes:
            at = item_end(toks, at)
            continue
        if not any(a[2] == "cube" for a in attributes):
            continue
        end = item_end(toks, at)
        kept = [t for a in attributes if a[2] not in ("allow", "expect", "doc") for t in a]
        body = kept + toks[at:end]
        body = [t for t, after in zip(body, body[1:] + [""]) if t != "," or after not in CLOSE or not after]
        head = toks[at:end]
        kind = next(i for i, t in enumerate(head) if t in ("fn", "impl", "trait", "struct", "enum"))
        name = head[kind + 1] if head[kind] != "impl" else " ".join(head[kind : head.index("{")])
        out.append((name, " ".join(body)))
        at = end
    return out


def sources(rev):
    """(path, text) of every Rust file outside directories and files named `tests`."""
    git = ["git", "-C", str(ROOT)]
    if rev is None:
        listed = subprocess.run(
            git + ["ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.rs"],
            check=True, capture_output=True, text=True,
        ).stdout
        files = ((p, ROOT / p) for p in sorted(set(filter(None, listed.split("\0")))))
        found = [(p, f.read_text()) for p, f in files if f.exists()]
    else:
        tar = subprocess.run(git + ["archive", "--format=tar", rev], check=True, capture_output=True)
        with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as archive:
            found = [
                (m.name, archive.extractfile(m).read().decode())
                for m in archive
                if m.isfile() and m.name.endswith(".rs")
            ]
    return [(p, t) for p, t in found if "tests" not in pathlib.PurePath(p).with_suffix("").parts]


def kernels(files):
    """(crate, name) -> the texts of its items, with their count."""
    out = defaultdict(Counter)
    for path, text in files:
        for name, body in items(text):
            out[path.split("/")[0], name][body] += 1
    return out


def differences(base, head, removed):
    """What differs between two results of `kernels`, one line each."""
    out = []
    for key in sorted(base.keys() | head.keys() | removed):
        what = "/".join(key)
        if key in removed:
            if key in head:
                out.append(f"{what}: listed as removed, but still there")
            elif key not in base:
                out.append(f"{what}: listed as removed, but not in the base")
        elif key not in head:
            out.append(f"{what}: removed")
        elif key not in base:
            out.append(f"{what}: new")
        elif base[key] != head[key]:
            out.append(f"{what}: changed")
    return out


def self_test():
    base = """
        /// Doc. #[cube] fn no() {}
        #[cube(launch_unchecked)] #[allow(dead_code)]
        pub fn k<F: Float>(a: &[F], n: u32) { let c = '{'; /* } /* } */ */ let s = "}"; f(a, n) }
        #[cube] fn gone(x: u32) -> u32 { x }
        #[cube] fn old<N: Size>(x: Vector<u32, N>) -> [u32; 2] { x }
        #[cfg(test)] mod tests { #[cube] fn probe() {} }
        gpu_tests! { #[cube] fn probe2() {} }
    """
    same = base.replace("(a: &[F], n: u32)", "(\n  a: &[F], // comment\n  n: u32,\n)")
    listed = {("c", "gone")}
    without = same.replace("#[cube] fn gone(x: u32) -> u32 { x }", "")
    of = lambda text: kernels([("c/src/lib.rs", text)])
    assert {name for _, name in of(base)} == {"k", "gone", "old"}, of(base)
    cases = [
        (without, []),
        (same, ["c/gone: listed as removed, but still there"]),
        (without.replace("f(a, n)", "f(a, n + 1)"), ["c/k: changed"]),
        (without.replace("launch_unchecked", "launch"), ["c/k: changed"]),
        (without.replace("fn old", "fn renamed"), ["c/old: removed", "c/renamed: new"]),
    ]
    for text, want in cases:
        got = differences(of(base), of(text), listed)
        assert got == want, (got, want)
    print("check-kernel-bodies.py: self-test ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--head")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    base, head = kernels(sources(args.base)), kernels(sources(args.head))
    if not base or not head:
        sys.exit("check-kernel-bodies.py: no #[cube] item found")
    found = differences(base, head, REMOVED)
    for line in found:
        print(f"FAIL  {line}")
    count = sum(sum(c.values()) for c in head.values())
    print(f"check-kernel-bodies.py: {count} items, {len(REMOVED)} removed, {len(found)} other differences "
          f"from {args.base}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
