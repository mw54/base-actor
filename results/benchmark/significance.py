import sys
import pandas as pd
import numpy as np
from scipy import stats
import scikit_posthocs as sp

df = pd.read_csv(sys.argv[1])
output_path = sys.argv[2]

sigs = list()
for metric in df["metric"].unique():
    subset = df[df["metric"] == metric].pivot(index="molecule", columns="method", values="value")
    stat, pval = stats.friedmanchisquare(*subset.to_dict('list').values())
    posthoc = sp.posthoc_nemenyi_friedman(subset).melt(ignore_index=False, var_name="other", value_name="nemenyi").reset_index(drop=False, names="this")
    comparisons = pd.DataFrame(np.sort(posthoc[["this", "other"]], axis=1))
    posthoc = posthoc[~comparisons.duplicated() & (posthoc["this"] != posthoc["other"])]
    posthoc["metric"] = metric
    posthoc["friedman"] = pval
    posthoc = posthoc[["metric", "this", "other", "friedman", "nemenyi"]]
    sigs.append(posthoc)

sigs = pd.concat(sigs, ignore_index=True)
sigs.to_csv(output_path, index=False)
