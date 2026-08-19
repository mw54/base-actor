import sys
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import pandas as pd

df_csv = sys.argv[1]
metric = sys.argv[2]
legend = int(sys.argv[3])
output_path = sys.argv[4]

df = pd.read_csv(df_csv)
df = df[df["metric"] == metric]

cmap = sns.color_palette('viridis', as_cmap=True)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=df["length"].min(), vmax=df["length"].max()))
plt.figure(figsize=(3, 3), dpi=300)
axis = sns.stripplot(df, x="method", y="value", hue="length", hue_norm=sm.norm, palette=cmap, legend=False)
sns.boxplot(df, x="method", y="value", showfliers=False, boxprops={'facecolor': 'None'}, ax=axis)
axis.set_xticks(axis.get_xticks())
axis.set_xticklabels(axis.get_xticklabels(), rotation=30, ha='right')
plt.ylabel(sys.argv[2])
plt.xlabel("Method")
if legend:
    plt.colorbar(sm, ax=axis, label=hue_display, pad=0.02, shrink=0.8)
plt.tight_layout()
plt.savefig(output_path)
