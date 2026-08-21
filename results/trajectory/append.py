import torch
import io
import openmm.app as app
import sqlite3
import sys

trajectories_pt = sys.argv[1]
database_db = sys.argv[2]
structure_type = sys.argv[3]

database = sqlite3.connect(database_db)
trajectories = torch.load(trajectories_pt, map_location="cpu", weights_only=False)
predictions = dict()
for trajectory in trajectories:
    values = trajectory["values"].mean(dim=-1)
    index = values.argmin(dim=-1).item()
    source, = database.execute("SELECT structure FROM structures WHERE serial = ?", (trajectory["source"],)).fetchone()
    source = app.PDBFile(io.StringIO(source))
    buffer = io.StringIO()
    app.PDBFile.writeFile(source.topology, trajectory["positions"][index], buffer)
    structure = buffer.getvalue()
    database.execute("INSERT INTO structures (molecule, type, structure) VALUES (?, ?, ?)", (trajectory["molecule"], structure_type, structure))

database.commit()
