"""
03_selection.py -- the representative setting at each searched level (Method: choosing a setting; seconds). Reads
results/search/vertical/pool_s<level>.csv and Kay et al.'s data; writes results/selection/vertical_s<level>.{csv,json}:
the scored pool, best first, and the chosen setting with its check at Kay et al.'s N.

    python analyses/03_selection.py [--levels 25 30]
"""
import argparse

from mrmodel import banks, kay_data, search, selection
from mrmodel.model import DRIFT_RECORD
from mrmodel.population import PARAMETERS
from mrmodel.files import read_csv_frozen, write_csv, write_json
from mrmodel.paths import RESULTS

OUT = RESULTS / "selection"
COLUMNS = ["setting", "score", "s_detection", "s_magnitude", "p_aph", "p_ctl", "p_both", "s_rt_gap", "s_b_aph",
           "s_b_ctl", "s_acc_gap", "asym_rt_gap", "asym_acc_gap", "asym_minus_r_aph", "asym_r_ctl", "asym_b_aph",
           "asym_b_ctl", "asym_sd_rt_aph", "asym_sd_rt_ctl", "p_all_signs"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--levels", type=int, nargs="+", default=list(search.LEVELS))
    args = ap.parse_args()
    kay = kay_data.summary(kay_data.load())
    bank = banks.load("vertical")
    for level in args.levels:
        scored = selection.score(read_csv_frozen(RESULTS / "search" / "vertical" / f"pool_s{level}.csv"), kay)
        write_csv(scored[COLUMNS + list(PARAMETERS)], OUT / f"vertical_s{level}.csv")
        top = scored.iloc[0]
        rec = selection.record(scored, "vertical", level, selection.check(bank, level, top))
        rec["drift"], rec["box"] = DRIFT_RECORD, search.BOX_RECORD        # what the setting was chosen under
        write_json(rec, OUT / f"vertical_s{level}.json")
        c = rec["check"]
        print(f"[vertical s_jit {level}] {len(scored)} certified settings; chosen: {rec['setting']} "
              f"(score {rec['score']:.3f}): " + ", ".join(f"{k} {v:.3f}" for k, v in rec["params"].items()))
        print(f"   at Kay et al.'s N, seeds {rec['check_seeds']}: r aph {sum(c['r_aph']) / 5:+.2f}, "
              f"ctl {sum(c['r_ctl']) / 5:+.2f}; RT gap {sum(c['rt_gap']) / 5:+.0f} ms; accuracy gap "
              f"{sum(c['acc_gap']) / 5:+.3f}; b aph {sum(c['b_aph']) / 5:+.0f}, ctl {sum(c['b_ctl']) / 5:+.0f} ms")


if __name__ == "__main__":
    main()
