"""
05_experiments.py -- 1000 simulated experiments of Kay et al.'s design and size at the representative setting, s_jit 25
(Results; about 12 min on 8 cores), and at the s_jit 30 setting (supplementary). The rotation stage is fitted to the
experiments' group means and Kay et al.'s group-level data.

Writes results/experiments/vertical_s<level>_raw.npz (the comparison stage of every experiment), _replicates.csv (Kay et
al.'s statistics per experiment and speed setting), _summary.csv (medians, central 95%, Kay et al.'s value and where it
falls) and _rotation_stage.json (the setting and the fitted rotation stage).

    python analyses/05_experiments.py [--levels 25 30] [--reps 1000] [--workers 8] [--reuse]
--reuse takes the comparison stage from a saved _raw.npz made from the same bank, setting and seeds.
"""
import argparse
import json

from mrmodel import banks, experiments, kay_data
from mrmodel.model import DRIFT_RECORD
from mrmodel.population import GROUPS, Setting
from mrmodel.files import write_csv, write_json
from mrmodel.paths import RESULTS

OUT = RESULTS / "experiments"


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--levels", type=int, nargs="+", default=[25, 30])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    kay = kay_data.summary(kay_data.load())
    bank_path = banks.path_for("vertical")
    for level in args.levels:
        chosen = json.loads((RESULTS / "selection" / f"vertical_s{level}.json").read_text(encoding="utf-8"))
        setting = Setting.from_params(chosen["params"])
        tag = OUT / f"vertical_s{level}"
        key = experiments.raw_key(bank_path, level, setting, args.reps)
        raw = experiments.load_raw(f"{tag}_raw.npz", key) if args.reuse else None
        if raw is None:
            print(f"[vertical s_jit {level}] setting {chosen['setting']}: simulating {args.reps} experiments ...",
                  flush=True)
            raw = experiments.simulate(bank_path, level, setting, args.reps, args.workers)
            experiments.save_raw(f"{tag}_raw.npz", raw, key)
        c, fit = experiments.fit_rotation_stage(raw, kay)
        reps = experiments.replicate_rows(raw, c)
        write_csv(reps, f"{tag}_replicates.csv")
        summ = experiments.summarize(reps, experiments.kay_reference(kay))
        write_csv(summ, f"{tag}_summary.csv")
        record = {"imprecision": "vertical", "s_jit": level, "setting": chosen["setting"], "params": chosen["params"],
                  "drift": DRIFT_RECORD, "reps": args.reps, "seed0": experiments.SEED0, "rotation_stage": c,
                  "window_rt_sd_fitted": fit["window_rt_sd_fitted"], "rt0_sd_fitted": fit["rt0_sd_fitted"],
                  "window_rt_sd_kay": {g: kay["groups"][g]["win_rt_sd"] for g in GROUPS},
                  "comparison_stage_group_means": {g: {"rt": fit["model_rt"][g].tolist(),
                                                       "acc": fit["model_acc"][g].tolist()} for g in GROUPS}}
        write_json(record, f"{tag}_rotation_stage.json")
        print(f"[vertical s_jit {level}] rotation stage: rho {c['rho']:.2f} ms/deg, rho0 {c['rho0']:.0f} ms, "
              f"k0 {c['k0']:.3f}, k1 {c['k1']:.5f}/deg, sigma_phi {c['sigma_phi']:.2f}, sigma_psi {c['sigma_psi']:.2f}")
        s = summ[summ.setting == "kay_speed_spread"].set_index("statistic")
        for k in ("rt_gap", "acc_gap", "spearman_aph", "pearson_ctl", "b_aph", "b_ctl"):
            x = s.loc[k]
            print(f"   {k:13s} model {x.model_median:+9.3f} [{x.model_lo95:+.3f}, {x.model_hi95:+.3f}]   "
                  f"Kay {x.kay:+.3f}")


if __name__ == "__main__":
    main()
