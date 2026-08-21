import sqlite3
import matplotlib.pyplot as plt
import sys

database_db = sys.argv[1]
num_bins = int(sys.argv[2])
title = sys.argv[3]
output_path = sys.argv[4]

database = sqlite3.connect(database_db)
data, = zip(*database.execute("SELECT length FROM molecules").fetchall())

plt.figure(figsize=(3, 3), dpi=300)
plt.hist(data, bins=num_bins, edgecolor="white")
plt.xlabel("Length")
plt.ylabel("Frequency")
plt.xlim(12, 128)
plt.title(title)
plt.tight_layout()
plt.savefig(output_path)
