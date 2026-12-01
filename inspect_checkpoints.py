import json
import sys
import zipfile
from pathlib import Path

FIELDS = ["num_timesteps", "n_envs", "learning_rate", "clip_range",
          "n_steps", "batch_size", "n_epochs", "gamma", "policy_kwargs"]


def readable(v):
    if isinstance(v, dict):
        v = {k: x for k, x in v.items() if k != ":serialized:"}
        if set(v) == {":type:"}:
            return v[":type:"]
    return v


def inspect(zip_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        data = json.loads(z.read("data"))
    run_dir = zip_path.parent
    print("=" * 100)
    print(zip_path)
    for key in ("observation_space", "action_space"):
        sp = readable(data.get(key, {}))
        print(f"  {key}:")
        if isinstance(sp, dict):
            for k in (":type:", "spaces", "_shape", "shape", "dtype", "low_repr", "high_repr"):
                if k in sp:
                    print(f"     {k}: {sp[k]}")
    pc = data.get("policy_class", {})
    if isinstance(pc, dict) and "__init__" in pc:
        print(f"  policy: {pc['__init__'].split()[1].split('.')[0]}")
    for f in FIELDS:
        if f in data:
            print(f"  {f}: {readable(data[f])}")
    siblings = sorted(p.name for p in run_dir.iterdir())
    print(f"  files in run dir: {siblings}")
    hints = [p for p in run_dir.rglob("*") if p.suffix in (".pkl", ".json", ".yaml", ".txt", ".log")
             or "tfevents" in p.name]
    for h in hints:
        print(f"    hint: {h.relative_to(run_dir)}")


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    zips = [root] if root.suffix == ".zip" else sorted(root.rglob("*.zip"))
    for zp in zips:
        try:
            inspect(zp)
        except Exception as e:
            print(f"{zp}: {e}")
