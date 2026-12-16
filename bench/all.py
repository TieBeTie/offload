"""Every memory manager in a process of its own, results into bench/results/results.jsonl."""
import json, subprocess, sys
from pathlib import Path

here = Path(__file__).parent
runs = [["cuda"], ["model"], ["sequential"], ["block"], ["leaf"]] + [["offload", "--budget", b] for b in sys.argv[1:]]
with open(here / "results" / "results.jsonl", "a", encoding="utf-8") as out:
    for run in runs:
        done = subprocess.run([sys.executable, str(here / "run.py"), *run], capture_output=True, text=True)
        line = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else json.dumps(dict(mode=run[0], error=done.stderr[-400:]))
        print(line[:200], flush=True)
        out.write(line + "\n")
