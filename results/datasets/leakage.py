from Bio.Align import PairwiseAligner
from tqdm import tqdm
import multiprocessing as mp
import subprocess as sp
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import tempfile
import sqlite3
import sys

train_db = sys.argv[1]
test_db = sys.argv[2]
mode = sys.argv[3]
num_workers = int(sys.argv[4])
output_path = sys.argv[5]

def sequence(args):
    source_serial, source_sequence, target_serial, target_sequence = args
    aligner = PairwiseAligner(mode="global", match_score=2.0, mismatch_score=-2.0, open_gap_score=-4.0, extend_gap_score=-1.0)
    alignments = aligner.align(source_sequence, target_sequence)
    length = alignments[0].shape[1]
    matches = alignments[0].counts().identities
    identity = float(matches / length)
    return source_serial, target_serial, identity

def structure(args):
    source_serial, source_structure, target_serial, target_structure = args
    with tempfile.NamedTemporaryFile("w") as source_file, tempfile.NamedTemporaryFile("w") as target_file:
        source_file.write(source_structure)
        target_file.write(target_structure)
        source_file.flush()
        target_file.flush()
        output = sp.run(["USalign", source_file.name, target_file.name, "-mol", "RNA", "-TMscore", "0", "-outfmt", "2"], capture_output=True, text=True, check=True).stdout
    tm_score = float(output.split('\n')[1].split('\t')[3])
    return source_serial, target_serial, tm_score

train_conn = sqlite3.connect(train_db)
test_conn = sqlite3.connect(test_db)

if mode == "sequence":
    train_cursor = train_conn.execute("SELECT serial, sequence FROM molecules")
    test_cursor = test_conn.execute("SELECT serial, sequence FROM molecules")
    train_data = dict(train_cursor.fetchall())
    test_data = dict(test_cursor.fetchall())
    processor = sequence
    label = "Sequence Identity"
elif mode == "structure":
    train_cursor = train_conn.execute("SELECT molecule, structure FROM structures WHERE type = 'reference'")
    test_cursor = test_conn.execute("SELECT molecule, structure FROM structures WHERE type = 'reference'")
    train_data = dict(train_cursor.fetchall())
    test_data = dict(test_cursor.fetchall())
    processor = structure
    label = "TM-Score"
else:
    raise ValueError(mode)

tasks = [(train_key, train_value, test_key, test_value) for test_key, test_value in test_data.items() for train_key, train_value in train_data.items()]
data = {"train": list(), "test": list(), "value": list()}
with mp.Pool(num_workers) as pool:
    for train_key, test_key, value in tqdm(pool.imap(processor, tasks), total=len(tasks), desc="Leakage"):
        data["train"].append(train_key)
        data["test"].append(test_key)
        data["value"].append(value)

test_cursor = test_conn.execute("SELECT serial, identifier FROM molecules")
test_identifiers = dict(test_cursor.fetchall())
data = pd.DataFrame(data)
data["identifier"] = data["test"].map(test_identifiers)
data = data.sort_values("identifier")

plt.figure(figsize=(6, 3), dpi=300)
sns.stripplot(data, x="identifier", y="value", size=2.5)
sns.boxplot(data, x="identifier", y="value", showfliers=False, boxprops={'facecolor': 'None'})
plt.xlabel("Test Case")
plt.ylabel(label)
plt.ylim(-0.05, 1.05)
plt.xticks(rotation=30, ha='right')
plt.title("Training Against Test Set")
plt.tight_layout()
plt.savefig(output_path)
