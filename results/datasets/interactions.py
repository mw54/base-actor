import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import barnaba as bb
import tempfile
import pandas as pd
import multiprocessing as mp
import sys
from tqdm import tqdm

database_db = sys.argv[1]
num_workers = int(sys.argv[2])
marker_size = float(sys.argv[3])
title = sys.argv[4]
output_path = sys.argv[5]

def worker(args):
    molecule, length, structure = args
    interactions = {"Parallel Stack": set(), "Anti-Parallel Stack": set(), "Canonical Pair": set(), "Non-Canonical Pair": set(), "Unknown Pair": set()}
    with tempfile.NamedTemporaryFile("w", suffix=".pdb") as pdb_file:
        pdb_file.write(structure)
        pdb_file.flush()
        stacks, pairs, residues = bb.annotate(pdb_file.name)
        for bases, stack in zip(stacks[0][0], stacks[0][1]):
            if stack in ['>>', '<<']:
                interactions["Parallel Stack"].update(bases)
            else:
                interactions["Anti-Parallel Stack"].update(bases)
        for bases, pair in zip(pairs[0][0], pairs[0][1]):
            if pair == "WCc":
                interactions["Canonical Pair"].update(bases)
            elif pair == "XXX":
                interactions["Unknown Pair"].update(bases)
            else:
                interactions["Non-Canonical Pair"].update(bases)
    proportions = {k: len(v) / length for k, v in interactions.items()}
    return molecule, proportions

database = sqlite3.connect(database_db)
tasks = database.execute("""
    WITH refs AS (SELECT * FROM structures WHERE type = 'reference')
    SELECT molecules.serial, molecules.length, refs.structure
    FROM refs
    JOIN molecules ON molecules.serial = refs.molecule
""").fetchall()
df = {"molecule": [], "interaction": [], "proportion": []}
with mp.Pool(num_workers) as pool:
    for molecule, proportions in tqdm(pool.imap(worker, tasks), total=len(tasks), desc="Load"):
        for interaction, proportion in proportions.items():
            df["molecule"].append(molecule)
            df["interaction"].append(interaction)
            df["proportion"].append(proportion)

df = pd.DataFrame(df)

plt.figure(figsize=(3, 3), dpi=300)
sns.stripplot(df, x="interaction", y="proportion", size=marker_size)
sns.boxplot(df, x="interaction", y="proportion", showfliers=False, boxprops={'facecolor': 'None'})
plt.xlabel("Interaction")
plt.ylabel("Proportion")
plt.ylim(-0.05, 1.05)
plt.xticks(rotation=20, ha='right')
plt.title(title)
plt.tight_layout()
plt.savefig(output_path)
