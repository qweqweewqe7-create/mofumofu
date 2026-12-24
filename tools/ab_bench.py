#!/usr/bin/env python3
"""ab_bench.py: ABBA A/B benchmark for mofu and the dedicated engines.

Each block runs A, B, B, A, so slow drift (thermals, file cache, background load) hits both sides
equally. --pairs N runs N blocks, giving 2N samples per variant and 2N paired deltas.

Commands run through the shell. In a command, {json} becomes a fresh per-run JSON path and {log}
becomes a per-run log path. The metric comes from either
  --metric PATH   a dotted path into the run's JSON (mofu --json), e.g. summary.decode.tok_s,
                  passes[1].decode.p50_ms
  --regex RE      the first capture group of the last stdout match, e.g. "Decode.*?([\\d.]+) tok/s"
--a-metric/--b-metric/--a-regex/--b-regex set the source per variant, so a dedicated engine's stdout
can be compared with mofu's JSON in one ABBA run.

Example (single RX 9070 XT, mofu DeepSeek, frozen vs async placement):
  python tools/ab_bench.py --mode single-gpu --env HIP_VISIBLE_DEVICES=1 --path-prepend %ROCM%\\bin ^
    --a-name frozen --a-cmd "bin\\mofu.exe M.gguf --primary 0 --steps 65 --warmup 8 --json {json} --tokens 1 100 200" ^
    --b-name async  --b-cmd "bin\\mofu.exe M.gguf --primary 0 --steps 65 --warmup 8 --placement async --json {json} --tokens 1 100 200" ^
    --metric summary.decode.tok_s --pairs 5 --out ab.json

The run is labelled single-gpu or dual-gpu: --mode, else the mofu JSON "mode" field, else the
number of IDs in HIP_VISIBLE_DEVICES. Logits are never stored.
"""
import argparse, datetime, json, math, os, re, shutil, statistics, subprocess, sys, tempfile, time


def die(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


def pct(sorted_vals, q):
    """Linear interpolation percentile (numpy default) over a sorted list."""
    if not sorted_vals:
        return None
    x = q * (len(sorted_vals) - 1)
    i = int(math.floor(x))
    if i + 1 >= len(sorted_vals):
        return sorted_vals[i]
    return sorted_vals[i] + (sorted_vals[i + 1] - sorted_vals[i]) * (x - i)


def summarize(vals):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return {"n": 0}
    return {
        "n": len(v), "median": statistics.median(v), "mean": statistics.fmean(v),
        "min": v[0], "max": v[-1], "p95": pct(v, 0.95),
        "stdev": statistics.stdev(v) if len(v) > 1 else 0.0,
    }


_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(-?\d+)\]")


def lookup(doc, path):
    cur = doc
    for name, index in _PATH_TOKEN.findall(path):
        if name:
            if not isinstance(cur, dict) or name not in cur:
                return None
            cur = cur[name]
        else:
            i = int(index)
            if not isinstance(cur, list) or not -len(cur) <= i < len(cur):
                return None
            cur = cur[i]
    return cur if isinstance(cur, (int, float)) and not isinstance(cur, bool) else None


def parse_env(items):
    out = {}
    for item in items or []:
        k, sep, v = item.partition("=")
        if not sep or not k:
            die(f"bad --env value {item!r}, expected KEY=VALUE")
        out[k] = v
    return out


def mode_from_env(env):
    devs = env.get("HIP_VISIBLE_DEVICES")
    if devs is None:
        return None
    n = len([d for d in devs.split(",") if d.strip()])
    return "single-gpu" if n == 1 else "dual-gpu" if n == 2 else f"{n}-gpu"


def run_once(variant, cmd, env, workdir, idx, args):
    jpath = os.path.join(workdir, f"{idx:03d}_{variant}.json")
    lpath = os.path.join(workdir, f"{idx:03d}_{variant}.log")
    full = cmd.replace("{json}", f'"{jpath}"').replace("{log}", f'"{lpath}"')
    t0 = time.perf_counter()
    try:
        p = subprocess.run(full, shell=True, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=args.timeout)
        out, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.stdout or "") if isinstance(e.stdout, str) else "", -9
    wall = time.perf_counter() - t0
    with open(lpath, "a", encoding="utf-8") as f:
        f.write(f"# {full}\n{out}\n# exit={rc} wall_s={wall:.2f}\n")
    doc = None
    if os.path.exists(jpath):
        try:
            with open(jpath, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError):
            doc = None
    def from_regex(rx):
        hits = re.findall(rx, out)
        last = hits[-1] if hits else None
        if isinstance(last, tuple):
            last = last[0]
        try:
            return float(last) if last is not None else None
        except ValueError:
            return None

    metrics = {}
    for m in args.metric or []:
        metrics[m] = lookup(doc, m) if doc else None
    if args.regex:
        metrics["regex"] = from_regex(args.regex)
    # Per-variant overrides for the primary metric (e.g. dedicated engine stdout vs mofu JSON).
    own_rx, own_metric = getattr(args, f"{variant.lower()}_regex"), getattr(args, f"{variant.lower()}_metric")
    if own_rx:
        metrics["primary"] = from_regex(own_rx)
    elif own_metric:
        metrics["primary"] = lookup(doc, own_metric) if doc else None
    else:
        metrics["primary"] = metrics.get(args.metric[0] if args.metric else "regex")
    return {"variant": variant, "exit": rc, "wall_s": round(wall, 3), "metrics": metrics,
            "mode": doc.get("mode") if isinstance(doc, dict) else None, "log": lpath}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-cmd", required=True)
    ap.add_argument("--b-cmd", required=True)
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--pairs", type=int, default=5, help="ABBA blocks (2 samples per variant each)")
    ap.add_argument("--warmup-runs", type=int, default=1, help="untimed A runs first (file cache)")
    ap.add_argument("--metric", action="append", help="JSON path; repeatable, the first is primary")
    ap.add_argument("--regex", help="stdout regex with one capture group (used when no --metric)")
    ap.add_argument("--a-metric", help="JSON path for A's primary value (overrides --metric)")
    ap.add_argument("--b-metric", help="JSON path for B's primary value (overrides --metric)")
    ap.add_argument("--a-regex", help="stdout regex for A's primary value (overrides --metric/--regex)")
    ap.add_argument("--b-regex", help="stdout regex for B's primary value (overrides --metric/--regex)")
    ap.add_argument("--lower-is-better", action="store_true", help="e.g. latency metrics")
    ap.add_argument("--mode", choices=["single-gpu", "dual-gpu"], help="GPU mode label")
    ap.add_argument("--env", action="append", help="KEY=VALUE for both variants")
    ap.add_argument("--env-a", action="append", help="KEY=VALUE for A only")
    ap.add_argument("--env-b", action="append", help="KEY=VALUE for B only")
    ap.add_argument("--path-prepend", action="append", help="directory prepended to PATH")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per run")
    ap.add_argument("--keep-logs", help="directory for per-run logs/JSON (default: temp, removed)")
    ap.add_argument("--out", help="result JSON path")
    args = ap.parse_args()
    if args.pairs < 1 or args.warmup_runs < 0:
        die("--pairs must be >= 1 and --warmup-runs >= 0")
    for v in "ab":
        if not (args.metric or args.regex or getattr(args, f"{v}_metric") or getattr(args, f"{v}_regex")):
            die(f"no metric for {v.upper()}: give --metric (mofu JSON), --regex (stdout) or --{v}-metric/--{v}-regex")
    primary = "primary"
    metric_desc = {v: getattr(args, f"{v}_regex") or getattr(args, f"{v}_metric") or
                   (args.metric[0] if args.metric else args.regex) for v in "ab"}

    base = dict(os.environ)
    if args.path_prepend:
        base["PATH"] = os.pathsep.join(args.path_prepend + [base.get("PATH", "")])
    base.update(parse_env(args.env))
    env_a = {**base, **parse_env(args.env_a)}
    env_b = {**base, **parse_env(args.env_b)}
    mode_a, mode_b = mode_from_env(env_a), mode_from_env(env_b)

    workdir = args.keep_logs or tempfile.mkdtemp(prefix="ab_bench_")
    os.makedirs(workdir, exist_ok=True)
    plan = [("A", args.a_cmd, env_a)] * args.warmup_runs
    for _ in range(args.pairs):
        plan += [("A", args.a_cmd, env_a), ("B", args.b_cmd, env_b), ("B", args.b_cmd, env_b), ("A", args.a_cmd, env_a)]

    runs = []
    for idx, (variant, cmd, env) in enumerate(plan):
        warm = idx < args.warmup_runs
        r = run_once(variant, cmd, env, workdir, idx, args)
        r["warmup"] = warm
        runs.append(r)
        val = r["metrics"].get(primary)
        print(f"[{idx + 1}/{len(plan)}] {'warmup ' if warm else ''}{variant} exit={r['exit']} "
              f"{primary}={val} wall={r['wall_s']:.1f}s", flush=True)
        if r["exit"] != 0:
            print(f"  run failed, see {r['log']}", flush=True)

    timed = [r for r in runs if not r["warmup"]]
    samples = {v: [r["metrics"].get(primary) for r in timed if r["variant"] == v] for v in "AB"}
    failed = [r for r in timed if r["exit"] != 0 or r["metrics"].get(primary) is None]

    # Paired deltas: inside each ABBA block, (A1,B1) and (B2,A2).
    paired = []
    for k in range(args.pairs):
        a1, b1, b2, a2 = (timed[4 * k + j]["metrics"].get(primary) for j in range(4))
        for a, b in ((a1, b1), (a2, b2)):
            if a not in (None, 0) and b is not None:
                paired.append(100.0 * (b - a) / a)

    sa, sb = summarize(samples["A"]), summarize(samples["B"])
    delta = None
    if sa.get("n") and sb.get("n") and sa["median"]:
        delta = 100.0 * (sb["median"] - sa["median"]) / sa["median"]
    sp = summarize(paired)
    better = -1.0 if args.lower_is_better else 1.0
    if delta is None:
        verdict = "no valid samples"
    elif sp["n"] and sp["min"] <= 0 <= sp["max"]:
        verdict = "within noise (paired deltas straddle 0)"
    else:
        verdict = f"{args.b_name if delta * better > 0 else args.a_name} better by {abs(delta):.2f}% (median)"

    modes = {r["mode"] for r in timed if r["mode"]}
    mode = args.mode or (modes.pop() if len(modes) == 1 else None) or (mode_a if mode_a == mode_b else None)
    if mode is None:
        mode = "mixed" if mode_a and mode_b else "unknown"

    def clean_env(e):
        return {k: v for k, v in e.items() if k.startswith(("DSV41_", "G4_", "MOFU_")) or k == "HIP_VISIBLE_DEVICES"}

    result = {
        "tool": "ab_bench", "version": 1,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "mode": mode, "order": "ABBA", "pairs": args.pairs, "warmup_runs": args.warmup_runs,
        "higher_is_better": not args.lower_is_better,
        "variants": {
            "A": {"name": args.a_name, "cmd": args.a_cmd, "metric": metric_desc["a"], "env": clean_env(env_a),
                  "stats": sa, "samples": samples["A"]},
            "B": {"name": args.b_name, "cmd": args.b_cmd, "metric": metric_desc["b"], "env": clean_env(env_b),
                  "stats": sb, "samples": samples["B"]},
        },
        "delta_pct_median": delta,
        "paired_delta_pct": sp,
        "failed_runs": len(failed),
        "verdict": verdict,
        "runs": [{k: r[k] for k in ("variant", "warmup", "exit", "wall_s", "metrics")} for r in runs],
    }
    def fmt(s, key):
        v = s.get(key)
        return f"{v:.4g}" if isinstance(v, (int, float)) else "-"
    print(f"\nmode={mode} ({'lower' if args.lower_is_better else 'higher'} is better)")
    print(f"  metric A: {metric_desc['a']}\n  metric B: {metric_desc['b']}")
    for v, s, nm in (("A", sa, args.a_name), ("B", sb, args.b_name)):
        print(f"  {v} {nm:<16} n={s.get('n', 0)} median={fmt(s, 'median')} min={fmt(s, 'min')} "
              f"max={fmt(s, 'max')} p95={fmt(s, 'p95')}")
    if delta is not None:
        print(f"  delta(B vs A) median={delta:+.2f}% paired range=[{fmt(sp, 'min')}, {fmt(sp, 'max')}]%")
    print(f"  verdict: {verdict}" + (f"  ({len(failed)} failed runs)" if failed else ""))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    if not args.keep_logs:
        shutil.rmtree(workdir, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
