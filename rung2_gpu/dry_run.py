"""Keep dry runs out of production results, checkpoints and token caches."""
from pathlib import Path
from tempfile import mkdtemp


def isolate_outputs(args, parser):
    scratch = Path(mkdtemp(prefix="anchor-dry-"))
    for name, leaf in (("data_dir", "data"), ("ckpt_dir", "ckpts"), ("out_json", "results.json")):
        if not hasattr(args, name):
            continue
        path = Path(getattr(args, name))
        if path.resolve() == Path(parser.get_default(name)).resolve() or path.exists():
            setattr(args, name, str(scratch / leaf))
    print(f"Dry-run results: {args.out_json}", flush=True)
