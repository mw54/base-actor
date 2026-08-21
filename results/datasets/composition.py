import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import sys

database_db = sys.argv[1]
marker_size = float(sys.argv[2])
title = sys.argv[3]
output_path = sys.argv[4]

database = sqlite3.connect(database_db)
sequences, = zip(*database.execute("SELECT sequence FROM molecules").fetchall())

df = {"base": [], "proportion": []}
for sequence in sequences:
    for base in ["A", "C", "G", "U"]:
        df["base"].append(base)
        df["proportion"].append(sequence.count(base) / len(sequence))

df = pd.DataFrame(df)

plt.figure(figsize=(3, 3), dpi=300)
sns.stripplot(df, x="base", y="proportion", size=marker_size)
sns.boxplot(df, x="base", y="proportion", showfliers=False, boxprops={'facecolor': 'None'})
plt.xlabel("Nucleotide")
plt.ylabel("Proportion")
plt.ylim(-0.05, 0.69)
plt.title(title)
plt.tight_layout()
plt.savefig(output_path)
