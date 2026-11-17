"""
07_detection.py -- how often an experiment of Kay et al.'s size detects each within-group correlation (Results;
seconds, plus about a minute for the bootstrap): the share of the 1000 simulated experiments (kay_speed_spread), and,
as the benchmark, of 5000 replications drawn from Kay et al.'s own participants; at their alpha (.0125) and at .05.
Also how often the two correlation measures, Pearson's and Spearman's, agree in sign in the simulated experiments.

Writes results/detection/vertical_s25.txt.

    python analyses/07_detection.py
"""
import numpy as np

from mrmodel import detection, kay_data
from mrmodel.files import read_csv_frozen, write_text
from mrmodel.paths import RESULTS

LEVEL = 25
OUT = RESULTS / "detection"


def main():
    tag = f"vertical_s{LEVEL}"
    df = kay_data.load()
    rep = read_csv_frozen(RESULTS / "experiments" / f"{tag}_replicates.csv")
    rep = rep[rep.setting == "kay_speed_spread"]
    L = [f"[{tag}] detection: aphantasia Spearman r < 0 and controls Pearson r > 0, each significant; "
         f"{len(rep)} simulated experiments, {detection.B} replications drawn from Kay et al.'s participants"]
    for alpha in (kay_data.ALPHA_KAY, 0.05):
        m = detection.model_rates(rep, alpha)
        k = detection.kay_replications(df, alpha)
        L.append(f"alpha {alpha:.4f}: model aphantasia {m[0]:.3f}, controls {m[1]:.3f}, both {m[2]:.3f};  "
                 f"Kay replications {k[0]:.2f} / {k[1]:.2f} / {k[2]:.2f}")
    agree = {s: float((np.sign(rep[f"pearson_{s}"]) == np.sign(rep[f"spearman_{s}"])).mean()) for s in ("aph", "ctl")}
    L.append(f"Pearson's and Spearman's r agree in sign in {agree['aph']:.1%} of the experiments (aphantasia) and "
             f"{agree['ctl']:.1%} (controls)")
    text = "\n".join(L)
    write_text(OUT / f"{tag}.txt", text)
    print(text)


if __name__ == "__main__":
    main()
