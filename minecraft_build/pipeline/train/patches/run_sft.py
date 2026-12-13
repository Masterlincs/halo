"""sft.py with think_loss applied first (same argv). Run from /workspace: python /cfg/patches/run_sft.py cfg.yaml ..."""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import think_loss  # noqa: E402

think_loss.apply()
print("[think_loss] applied; THINK_LOSS_DEBUG =", os.environ.get("THINK_LOSS_DEBUG", "0"), flush=True)
sys.argv = ["scripts/training/sft.py", *sys.argv[1:]]
runpy.run_path("scripts/training/sft.py", run_name="__main__")
