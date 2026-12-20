"""Train PPO once. Every PPOConfig field is a flag.

  python scripts/train.py --env cartpole --backend warpenv --num-envs 4096 --log-path runs/cp.jsonl
  python scripts/train.py --env cartpole --backend gym --num-envs 4096
  python scripts/train.py --env snake --num-envs 16384 --total-steps 200000000 --stop-on-solve false
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import typing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from warpenv.rl.ppo import PPOConfig, train  # noqa: E402


def _bool(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "y"):
        return True
    if s.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {s!r}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hints = typing.get_type_hints(PPOConfig)
    for f in dataclasses.fields(PPOConfig):
        flag = "--" + f.name.replace("_", "-")
        hint = hints[f.name]
        if f.name == "profile_iters":
            ap.add_argument(flag, type=int, nargs=2, default=None, metavar=("START", "STOP"))
        elif hint is bool:
            ap.add_argument(flag, type=_bool, default=f.default)
        elif hint in (int, float, str):
            ap.add_argument(flag, type=hint, default=f.default)
        else:  # Optional[...]
            inner = [a for a in typing.get_args(hint) if a is not type(None)][0]
            ap.add_argument(flag, type=inner, default=f.default)
    return ap


def main():
    args = build_parser().parse_args()
    kw = vars(args)
    if kw["profile_iters"] is not None:
        kw["profile_iters"] = tuple(kw["profile_iters"])
    summary = train(PPOConfig(**kw))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
