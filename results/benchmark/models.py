import sys
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import pandas as pd
import sqlite3

df = pd.read_csv(sys.argv[1])
test_db = "/home/wentao/base-actor/data/test/test.db"
hue_column = "length"
hue_display = "Length"
output_path = sys.argv[2]

cursor = sqlite3.connect(test_db).cursor()
df[hue_column] = df["serial"].apply(lambda serial: cursor.execute(f"SELECT {hue_column} FROM molecules WHERE identifier = ?", (serial.split('-')[0],)).fetchone()[0])

cmap = sns.color_palette('viridis', as_cmap=True)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=df[hue_column].min(), vmax=df[hue_column].max()))
fig, axes = plt.subplots(nrows=1, ncols=len(df["score"].unique()), sharex=True, sharey=False, figsize=(10, 5), dpi=300, layout="constrained")
for display_name, axis in zip(df["score"].unique(), axes):
    sns.stripplot(df[df["score"] == display_name], x="model", y="value", hue=hue_column, hue_norm=sm.norm, palette=cmap, legend=False, ax=axis)
    sns.boxplot(df[df["score"] == display_name], x="model", y="value", showfliers=False, boxprops={'facecolor': 'None'}, ax=axis)
    axis.set_ylabel(None)
    axis.set_xlabel(None)
    axis.set_xticks(axis.get_xticks())
    axis.set_xticklabels(axis.get_xticklabels(), rotation=30, ha='right')
    axis.set_title(display_name)
plt.colorbar(sm, ax=axes, label=hue_display, pad=0.02, shrink=0.8)
fig.supxlabel("Model")
fig.supylabel("Score")
plt.savefig(output_path)
