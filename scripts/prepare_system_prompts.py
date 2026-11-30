#!/usr/bin/env python3
"""Generate the prompt-token file consumed by the asynchronous trainer."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dart_rollouter"))

if __name__ == "__main__":
    if not os.environ.get("MODEL_PATH"):
        raise SystemExit("Set MODEL_PATH to the UI-TARS checkpoint first.")
    os.chdir(ROOT)
    from src.core.task_loader import process_system_prompt
    process_system_prompt(str(ROOT / "evaluation_examples/examples"))
