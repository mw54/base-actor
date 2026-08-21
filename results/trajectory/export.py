import sqlite3
import openmm.app as app
import openmm.unit as unit
import json
import torch
import sys
import io

trajectories_pt = sys.argv[1]
trajectory_json = sys.argv[2]
output_dir = sys.argv[3]

database = sqlite3.connect(configs["environment_params"]["database_db"])
configs = json.load(open(trajectory_json, "r"))["simulation_params"]
trajectories = torch.load(trajectories_pt, map_location="cpu", weights_only=False)
for trajectory in trajectories:
    source, = database.execute("SELECT structure FROM structures WHERE serial = ?", (trajectory["source"],)).fetchone()
    structure = app.PDBFile(io.StringIO(source))
    with open(f"{output_dir}/{trajectory['molecule']}.pdb", "w") as file:
        file.write(source)
    with open(f"{output_dir}/{trajectory['molecule']}.dcd", "wb") as file:
        dcd = app.DCDFile(file, structure.topology, configs["timestep"]*unit.picosecond, configs["warmup"], configs["interval"])
        for frame in trajectory["positions"]:
            dcd.writeModel(frame.numpy() * unit.angstrom)
