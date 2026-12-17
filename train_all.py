r"""
Train all the robots, three random seeds each, several runs at once. Runs that
already have a saved robot in models/ are skipped.

    .\.venv\Scripts\python.exe train_all.py

Each run's output goes to results/training/<name>.log.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SEEDS = [0, 1, 2]
STEPS = 1_000_000
CONFIGS = {
    "plain": [],                                                # no safety layer
    "shield_c005": ["--shield", "--override-cost", "0.05"],     # filter almost free to lean on
    "shield_c050": ["--shield", "--override-cost", "0.5"],      # filter costs the learner
}


def main():
    logs = ROOT / "results" / "training"
    logs.mkdir(parents=True, exist_ok=True)

    runs = []
    for seed in SEEDS:
        for kind, extra in CONFIGS.items():
            name = f"ppo_{kind}_seed{seed}"
            if (ROOT / "models" / f"{name}.zip").exists():
                print(name, "already trained, skipping", flush=True)
                continue
            cmd = [sys.executable, str(ROOT / "train.py"), "--seed", str(seed), "--steps", str(STEPS), *extra]
            log = open(logs / f"{name}.log", "w")
            runs.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))

    for name, process, log in runs:
        code = process.wait()
        log.close()
        print(name, "finished" if code == 0 else f"FAILED (exit code {code})", flush=True)


if __name__ == "__main__":
    main()
