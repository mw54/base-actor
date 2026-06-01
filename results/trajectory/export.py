import torch
import io
import openmm.app as app
import sys

input_path = sys.argv[1]
output_path = sys.argv[2]

trajectories = torch.load(input_path, map_location="cpu", weights_only=False)
predictions = dict()
for serial, trajectory in trajectories.items():
    critics = trajectory["values"].min(dim=-1).values
    index = critics.argmin(dim=-1).item()
    
    pdb_file = app.PDBFile(io.StringIO(trajectory["initialization"]))
    buffer = io.StringIO()
    app.PDBFile.writeFile(pdb_file.topology, trajectory["positions"][index], buffer)

    prediction = dict()
    prediction["reference"] = trajectory["reference"]
    prediction["prediction"] = buffer.getvalue()
    prediction["positions"] = trajectory["positions"][index]
    predictions[serial] = prediction

torch.save(predictions, output_path)
