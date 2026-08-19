import torch
import sqlite3
import sys

conn = sqlite3.connect("/home/wentao/RNADaemon/data/test/test.db")
identifier_molecule = dict(conn.execute("SELECT identifier, serial FROM molecules").fetchall())
identifier_embedding = dict(conn.execute("WITH embedding AS (SELECT * FROM embeddings WHERE type = 'onehot') SELECT molecules.identifier, embedding.serial FROM molecules JOIN embedding ON molecules.serial = embedding.molecule").fetchall())
trajectory_pt = sys.argv[1]
data = torch.load(trajectory_pt, weights_only=False)
trajectories = list()
for key, val in data.items():
    identifier = key.split("-")[0]
    source = int(key.split("-")[1])
    trajectory = {"molecule": identifier_molecule[identifier], "source": source, "embedding": identifier_embedding[identifier]}
    for k in ['positions', 'velocities', 'metrics', 'states', 'actions', 'rewards', 'values']:
        trajectory[k] = val[k]
    trajectories.append(trajectory)

torch.save(trajectories, trajectory_pt)
