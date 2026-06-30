import sys
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import pandas as pd
import sqlite3

df = pd.read_csv(sys.argv[1])
df = df[df["score"] == sys.argv[2]]
test_db = "/home/wentao/base-actor/data/test/test.db"
hue_column = "length"
hue_display = "Length"
legend = int(sys.argv[3])
output_path = sys.argv[4]

cursor = sqlite3.connect(test_db).cursor()
df[hue_column] = df["serial"].apply(lambda serial: cursor.execute(f"SELECT {hue_column} FROM molecules WHERE identifier = ?", (serial.split('-')[0],)).fetchone()[0])

cmap = sns.color_palette('viridis', as_cmap=True)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=df[hue_column].min(), vmax=df[hue_column].max()))
plt.figure(figsize=(2, 3), dpi=300)
axis = sns.stripplot(df, x="model", y="value", hue=hue_column, hue_norm=sm.norm, palette=cmap, legend=False)
sns.boxplot(df, x="model", y="value", showfliers=False, boxprops={'facecolor': 'None'}, ax=axis)
axis.set_xticks(axis.get_xticks())
axis.set_xticklabels(axis.get_xticklabels(), rotation=30, ha='right')
plt.ylabel(sys.argv[2])
plt.xlabel("Model")
if legend:
    plt.colorbar(sm, ax=axis, label=hue_display, pad=0.02, shrink=0.8)
plt.tight_layout()
plt.savefig(output_path)
