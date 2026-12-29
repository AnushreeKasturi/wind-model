"""Rebuild every result from the raw files, in the right order (about two hours).

    python run_all.py
    python run_all.py run_wind.py 7    # resume from this step
"""
import subprocess
import sys
import time

ORDER = [("run_wind.py", [1, 2, 3, 4, 5, 8, 12, 6, 7, 9, 13, 14, 11]),
         ("run_solar.py", [1, 2, 3, 4, 5, 6, 7]),
         ("run_combined.py", [1, 2, 3, 5, 6, 7]),
         ("run_dsm.py", [1, 2, 3, 4]),
         ("run_novel.py", [1, 2, 3, 4]),
        ("run_iced.py", [1, 2, 3]),
         ("run_wind.py", [10]), ("run_combined.py", [4])]  # last two refresh web/index.html

jobs = [(script, n) for script, steps in ORDER for n in steps]
if len(sys.argv) == 3:
    jobs = jobs[jobs.index((sys.argv[1], int(sys.argv[2]))):]
for script, n in jobs:
    t = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", script, "--step", str(n)], stdout=subprocess.DEVNULL)
    print(f"{script} step {n}: {'ok' if r.returncode == 0 else 'FAILED'} ({time.time() - t:.0f} s)", flush=True)
    if r.returncode:
        sys.exit(r.returncode)
