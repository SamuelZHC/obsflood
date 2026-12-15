"""'chips' command: build chip sets (obsflood/chips/build.py; settings: the chips section of configs/core.yaml).

    python -m obsflood prepare chips corpus    --name corpus_dev                       [--force]
    python -m obsflood prepare chips bench     --dataset kurosiwo     --name bench_kurosiwo [--allow-official-test] [--force]
    python -m obsflood prepare chips bench     --dataset sen1floods11 --name bench_sen1floods11 [--allow-official-test]
    python -m obsflood prepare chips bench     --dataset c2sms        --name bench_c2sms          (S1 + S2, two labels)
    python -m obsflood prepare chips external  --dataset floodplanet  --name ref_floodplanet
    python -m obsflood prepare chips external  --dataset ufo          --name ref_ufo
    python -m obsflood prepare chips synthetic                                         (the synthetic world)
    python -m obsflood prepare chips list                                              (sets, chips, splits, sizes)
    python -m obsflood prepare chips check --name corpus_dev [--forward]               (value ranges, non-finite chips)

`--allow-official-test` decodes the official test splits (Kuro Siwo test, Sen1Floods11 test and Bolivia); the
exposure ledger records each split before its first decode. External builds resume after an interruption.
"""
from __future__ import annotations


def add_parser(sub, name: str, help_text: str) -> None:
    from ..core.options import add_options
    p = sub.add_parser(name, help=help_text, description=__doc__.split("\n\n")[0])
    actions = p.add_subparsers(dest="action", metavar="action")
    c = actions.add_parser("corpus", help="chips of the label-readable corpus tiles (the tile store)")
    c.add_argument("--name", default="corpus_dev")
    b = actions.add_parser("bench", help="chips of an official benchmark on its official splits")
    b.add_argument("--dataset", required=True, choices=("kurosiwo", "sen1floods11", "c2sms"))
    b.add_argument("--name", default=None, help="default bench_<dataset>")
    b.add_argument("--allow-official-test", action="store_true", help="decode the official test split(s) (ledger)")
    e = actions.add_parser("external", help="independent 3 m reference chips with Sentinel-1 evidence")
    e.add_argument("--dataset", required=True, choices=("floodplanet", "ufo"))
    e.add_argument("--name", default=None, help="default ref_<dataset>")
    s = actions.add_parser("synthetic", help="the synthetic world (offline)")
    lst = actions.add_parser("list", help="list the chip sets")
    k = actions.add_parser("check", help="value ranges of a sample of chips (and optionally a forward pass)")
    k.add_argument("--name", required=True, help="chip set name")
    k.add_argument("--sample", type=int, default=300, help="chips to read (seeded sample)")
    k.add_argument("--channels", default="post,pre,dprime", help="model channels for --forward")
    k.add_argument("--forward", action="store_true", help="also run the pretrained network in float16 and bfloat16")
    for a in (c, b, e, s, lst, k):
        add_options(a)
    k.set_defaults(func=_check)
    c.set_defaults(func=_corpus)
    b.set_defaults(func=_bench)
    e.set_defaults(func=_external)
    s.set_defaults(func=_synthetic)
    lst.set_defaults(func=_list)
    p.set_defaults(func=lambda args: (p.print_help(), 2)[1])


def _run(args, synthetic=None):
    from ..core.run import Run
    return Run.from_args(args, synthetic=synthetic)


def _done(r, name, res) -> int:
    from ..console import get_logger
    get_logger("chips").info(f"chip set {name}: {res}")
    return 0 if res.get("status") in ("built", "exists") else 1


def _corpus(args) -> int:
    from .build import build_set
    r = _run(args, synthetic=False)
    return _done(r, args.name, build_set(r, "corpus", args.name, {}, force=args.force))


def _bench(args) -> int:
    from .build import build_set
    r = _run(args, synthetic=False)
    name = args.name or f"bench_{args.dataset}"
    item = {"dataset": args.dataset, "allow_official_test": bool(args.allow_official_test)}
    return _done(r, name, build_set(r, "bench", name, item, force=args.force))


def _external(args) -> int:
    from .build import build_set
    r = _run(args, synthetic=False)
    name = args.name or f"ref_{args.dataset}"
    if args.force and r.chipset(name) is not None:
        import shutil
        shutil.rmtree(r.chips_root / name)
    return _done(r, name, build_set(r, "external", name, {"dataset": args.dataset}))


def _synthetic(args) -> int:
    from .build import synthetic_world
    r = _run(args, synthetic=True)
    paths = synthetic_world(r, force=args.force)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


def _list(args) -> int:
    from ..chips.format import ChipSet
    from ..io import is_done
    r = _run(args)
    root = r.chips_root
    if not root.is_dir():
        print(f"no chip sets under {root}")
        return 0
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
        if is_done(d):
            cs = ChipSet(d)
            print(f"{cs.name:<24} {len(cs):>7} chips {cs.info.get('events', 0):>5} events {size:8.2f} GB  "
                  f"{cs.info.get('splits')}")
        else:
            n = len(list((d / "chips").glob("*.npz"))) if (d / "chips").is_dir() else 0
            print(f"{d.name:<24} {n:>7} chips (incomplete: rerun its build to resume) {size:8.2f} GB")
    return 0


def _check(args) -> int:
    """Per array: finite range and non-finite share over a sample; chips with SAR outside the physical range; with
    --forward, chips whose logits are not finite under float16 / bfloat16 autocast."""
    import numpy as np
    from ..config import get
    from ..learn import channels as ch
    r = _run(args)
    cs = r.require_set(args.name)
    rng = np.random.default_rng(0)
    rows = [cs.rows[i] for i in sorted(rng.choice(len(cs), size=min(args.sample, len(cs)), replace=False))]
    stats: dict = {}
    extreme = []
    lo, hi = ch.SAR_DB_RANGE
    for row in rows:
        chip = cs.load(row)
        for key, value in chip.items():
            if key == "meta":
                continue
            a = np.asarray(value)
            s = stats.setdefault(key, {"min": np.inf, "max": -np.inf, "nonfinite": 0, "n": 0})
            f = a[np.isfinite(a)] if a.dtype.kind == "f" else a.ravel()
            if f.size:
                s["min"], s["max"] = min(s["min"], float(f.min())), max(s["max"], float(f.max()))
            s["nonfinite"] += int(a.size - (np.isfinite(a).sum() if a.dtype.kind == "f" else a.size))
            s["n"] += int(a.size)
        sar = np.asarray(chip["sar"], np.float32)
        out = np.isfinite(sar) & ((sar < lo) | (sar > hi))
        if out.any():
            extreme.append((row["chip_id"], int(out.sum()), float(np.nanmin(sar)), float(np.nanmax(sar))))
    print(f"{cs.name}: {len(rows)} of {len(cs)} chips read")
    print(f"{'array':<14} {'min':>12} {'max':>12} {'non-finite':>11}")
    for key, s in sorted(stats.items()):
        print(f"{key:<14} {s['min']:>12.4g} {s['max']:>12.4g} {s['nonfinite'] / max(s['n'], 1):>10.2%}")
    print(f"chips with SAR outside [{lo:g}, {hi:g}] dB: {len(extreme)}")
    for cid, n, mn, mx in extreme[:10]:
        print(f"  {cid}: {n} px, range {mn:.4g} .. {mx:.4g}")
    if not args.forward:
        return 0
    import torch
    from ..learn import nets
    from ..learn.train import device_of
    names = ch.expand([c for c in args.channels.split(",") if c])
    device = device_of(str(get(r.cfg, "learn.device", "auto")))
    net, prov = nets.build(get(r.cfg, "learn.arch", {}) or {}, names, 2, r.local, mechanism="early_concat")
    net.to(device).eval()
    dtypes = [torch.float16, torch.bfloat16] if device.type == "cuda" else [None]
    bad = {str(d): [] for d in dtypes}
    with torch.no_grad():
        for row in rows:
            chip = cs.load(row)
            if not ch.available(chip, names):
                continue
            x = torch.from_numpy(ch.build(chip, names))[None].to(device)
            for d in dtypes:
                with torch.autocast(device_type=device.type, dtype=d or torch.float32, enabled=d is not None):
                    z = net({"x": x})["logits"]
                if not torch.isfinite(z).all():
                    bad[str(d)].append(row["chip_id"])
    print(f"forward ({prov['weights']}, channels {names}):")
    for d, ids in bad.items():
        print(f"  {d}: {len(ids)} chips with non-finite logits {ids[:5]}")
    return 0
