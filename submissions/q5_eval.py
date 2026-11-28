"""Evaluation / ablation helper for the Q5 controller (training seeds only).

Run from Projet/starter_kit:
    python submissions/q5_eval.py --n 30                       # final controller, 30 train seeds per scenario
    python submissions/q5_eval.py --n 30 --cfg '{"hazards": false}'           # ablation: no obstacle constraints
    python submissions/q5_eval.py --n 30 --cfg '{"wind_model": false, "gust_pred": false, "wind_ff": false}'
    python submissions/q5_eval.py --n 30 --cfg '{"lead": 0.0, "proj": false}' # ablation: plain PD tracking
    python submissions/q5_eval.py --n 30 --no-per-sid                         # one setting for all scenarios
Options: --seed0 (first seed, default 0), --sids S01,S05, --out results.json
"""
import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from lander.env import FuelLander                      # noqa: E402
from lander.evaluate import run_episode, summarize      # noqa: E402
from lander.scenarios import SCENARIOS                  # noqa: E402


def worker(args):
    warnings.filterwarnings("ignore")
    import q5_ctrl
    cfg, per_sid, sid, seeds = args
    sc = SCENARIOS[sid]
    env = FuelLander(sc)
    pol = q5_ctrl.Q5Controller(sc.public_dict(), cfg, per_sid=per_sid)
    return [run_episode(env, pol, s)[0] for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--sids", default="all")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--no-per-sid", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    sids = list(SCENARIOS) if a.sids == "all" else a.sids.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.n))
    w = max(1, a.workers)
    jobs = [(cfg, not a.no_per_sid, sid, seeds[i::w]) for sid in sids for i in range(w) if seeds[i::w]]
    t0 = time.time()
    with Pool(w) as p:
        rows = [r for rs in p.map(worker, jobs) for r in rs]
    summ = summarize(rows)
    o = summ["overall"]
    print(f"OVERALL score {o['score']:.2f}  success {o['success']:.3f}  hazard {o['hazard']:.3f}  "
          f"fuel {o['fuel_success']:.2f}  ms/step {o['policy_ms']:.1f}  ({time.time() - t0:.0f} s)")
    for sid in sids:
        d = summ["per_scenario"][sid]
        print(f"  {sid}: score {d['score']:6.1f}  success {d['success']:.2f}  hazard {d['hazard']:.2f}  "
              f"crash {d['crash'] + d['hard']:.2f}  off_pad {d['off_pad']:.2f}  fuel {d['fuel_success']:.2f}")
    for r in rows:
        if r["outcome"] != "success":
            print(f"   fail {r['scenario']} seed {r['seed']}: {r['outcome']}  x_td {r['x_td']:.2f}  "
                  f"vx_td {r['vx_td']:.2f}  vy_td {r['vy_td']:.2f}")
    if a.out:
        json.dump(dict(cfg=cfg, summary=summ, episodes=rows), open(a.out, "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
