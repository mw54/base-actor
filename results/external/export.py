import torch
import sqlite3
import sys

database_db = sys.argv[1]
prediction_type = sys.argv[2]
reference_type = sys.argv[3]
output_path = sys.argv[4]

conn = sqlite3.connect(database_db)
cursor = conn.cursor()

cursor.execute("""
    WITH
        prediction AS (SELECT * FROM structures WHERE type = ?),
        reference AS (SELECT * FROM structures WHERE type = ?)
    SELECT molecules.identifier, prediction.serial, prediction.structure, reference.structure
    FROM molecules
    JOIN prediction ON molecules.serial = prediction.molecule
    JOIN reference ON molecules.serial = reference.molecule
""", (prediction_type, reference_type))

predictions = dict()
for identifier, serial, prediction, reference in cursor.fetchall():
    key = f"{identifier}-{serial}"
    predictions[key] = {
        "reference": reference,
        "prediction": prediction
    }

torch.save(predictions, output_path)
