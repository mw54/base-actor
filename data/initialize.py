import sqlite3
import sys

conn = sqlite3.connect(sys.argv[1])
cursor = conn.cursor()

query = """
    CREATE TABLE molecules (serial INTEGER PRIMARY KEY, database TEXT, identifier TEXT, description TEXT, length INTEGER NOT NULL, sequence TEXT NOT NULL);
    CREATE TABLE weights (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, uniform REAL DEFAULT 1.0, FOREIGN KEY(molecule) REFERENCES molecules(serial));
    CREATE TABLE embeddings (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, onehot BLOB NOT NULL, ernie BLOB NOT NULL, FOREIGN KEY(molecule) REFERENCES molecules(serial));
    CREATE TABLE refs (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, structure BLOB NOT NULL, FOREIGN KEY(molecule) REFERENCES molecules(serial));
    CREATE TABLE inits (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, structure BLOB NOT NULL, FOREIGN KEY(molecule) REFERENCES molecules(serial));
    CREATE TABLE simrna (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, structure BLOB NOT NULL, FOREIGN KEY(molecule) REFERENCES molecules(serial));
"""

cursor.executescript(query)
conn.commit()
