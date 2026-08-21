import sqlite3
import sys

database = sqlite3.connect(sys.argv[1])

query = """
    CREATE TABLE molecules (serial INTEGER PRIMARY KEY, database TEXT, identifier TEXT, description TEXT, length INTEGER NOT NULL, sequence TEXT NOT NULL);
    CREATE TABLE weights (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, type TEXT NOT NULL, weight REAL NOT NULL, FOREIGN KEY(molecule) REFERENCES molecules(serial));
    CREATE TABLE embeddings (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, type TEXT NOT NULL, embedding BLOB NOT NULL, FOREIGN KEY(molecule) REFERENCES molecules(serial));
    CREATE TABLE structures (serial INTEGER PRIMARY KEY, molecule INTEGER NOT NULL, type TEXT NOT NULL, structure BLOB NOT NULL, FOREIGN KEY(molecule) REFERENCES molecules(serial));
"""

database.executescript(query)
database.commit()
