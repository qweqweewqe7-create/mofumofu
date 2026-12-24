#!/usr/bin/env python3
"""compare.py a.bin b.bin [--tol T]: compare raw little-endian FP32 logits (a = reference)."""
import argparse, array, json, math, sys


def die(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


def load(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        die(f"cannot read {path}: {e}")
    if not data:
        die(f"{path} is empty")
    if len(data) % 4:
        die(f"{path} size {len(data)} is not a multiple of 4")
    v = array.array("f")
    assert v.itemsize == 4
    v.frombytes(data)
    if sys.byteorder == "big":
        v.byteswap()
    for i, x in enumerate(v):
        if not math.isfinite(x):
            die(f"{path} has nonfinite value {x} at index {i}")
    return v


def topk(v, k):
    return sorted(range(len(v)), key=lambda i: (-v[i], i))[:k]


def main():
    p = argparse.ArgumentParser(description="Compare two raw LE FP32 logits vectors.")
    p.add_argument("a"), p.add_argument("b")
    p.add_argument("--tol", type=float, default=1e-3, help="max relative L2 (default 1e-3)")
    args = p.parse_args()
    if not (math.isfinite(args.tol) and args.tol >= 0):
        die("--tol must be finite and >= 0")
    a, b = load(args.a), load(args.b)
    if len(a) != len(b):
        die(f"length mismatch: {len(a)} vs {len(b)}")
    n, k = len(a), min(10, len(a))
    ta, tb = topk(a, k), topk(b, k)
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    dot = math.fsum(x * y for x, y in zip(a, b))
    diff = math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)))
    max_abs = max(abs(x - y) for x, y in zip(a, b))
    cos = dot / (na * nb) if na > 0 and nb > 0 else None
    rel = diff / na if na > 0 else (0.0 if diff == 0 else math.inf)
    top1_match = ta[0] == tb[0]
    passed = top1_match and rel <= args.tol
    print(json.dumps({
        "n": n, "top1_a": ta[0], "top1_b": tb[0], "top1_match": top1_match,
        f"top{k}_overlap": len(set(ta) & set(tb)), "cosine": cos,
        "rel_l2": rel if math.isfinite(rel) else None, "max_abs_err": max_abs,
        "tol": args.tol, "pass": passed,
    }, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
