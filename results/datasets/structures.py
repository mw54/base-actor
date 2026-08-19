import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import forgi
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

motifs = {
    's': 'Stem',
    'h': 'Hairpin',
    'i': 'Bulge',
    'm': 'Multiloop',
    'f': 'Leader',
    't': 'Trailer'
}

def worker(args):
    molecule, structure = args
    with tempfile.NamedTemporaryFile("w", suffix=".pdb") as pdb_file:
        pdb_file.write(structure)
        pdb_file.flush()
        bg = forgi.load_rna(pdb_file.name, "pdb", allow_many=False, pdb_remove_pk=False, dissolve_length_one_stems=False)
        elements = bg.to_element_string()
        proportions = {motif: elements.count(code) / len(elements) for code, motif in motifs.items()}
    return molecule, proportions

cursor = sqlite3.connect(database_db).cursor()
cursor.execute("SELECT molecule, structure FROM structures WHERE type = 'reference'")
tasks = cursor.fetchall()
df = {"molecule": [], "motif": [], "proportion": []}
with mp.Pool(num_workers) as pool:
    for molecule, proportions in tqdm(pool.imap(worker, tasks), total=len(tasks), desc="Load"):
        for motif, proportion in proportions.items():
            df["molecule"].append(molecule)
            df["motif"].append(motif)
            df["proportion"].append(proportion)

df = pd.DataFrame(df)

plt.figure(figsize=(3, 3), dpi=300)
sns.stripplot(df, x="motif", y="proportion", size=marker_size)
sns.boxplot(df, x="motif", y="proportion", showfliers=False, boxprops={'facecolor': 'None'})
plt.xlabel("Motif")
plt.ylabel("Proportion")
plt.ylim(-0.05, 1.05)
plt.xticks(rotation=30, ha='right')
plt.title(title)
plt.tight_layout()
plt.savefig(output_path)
