import sys
import sqlite3
import pandas as pd
import tempfile
from rnadvisor.rnadvisor_cli import RNAdvisorCLI
import json
from tqdm import tqdm

configs = json.load(open(sys.argv[1], "r"))

def evaluate(predictions:dict[int,str], reference:str, scores:list[str], metrics:list[str]):
    file_structure = dict()
    with tempfile.TemporaryDirectory() as pred_dir, tempfile.NamedTemporaryFile("w", suffix=".pdb") as ref_file:
        ref_file.write(reference)
        ref_file.flush()
        for structure, prediction in predictions.items():
            file_structure[f"{structure}.pdb"] = structure
            pred_file = open(f"{pred_dir}/{structure}.pdb", "w")
            pred_file.write(prediction)
            pred_file.flush()
        cli = RNAdvisorCLI(pred_dir, scores, "/dev/null", ref_file.name, verbose=0)
        data, _ = cli.predict()

    data = data[metrics]
    data["structure"] = data.index.map(file_structure)
    data = data.reset_index(drop=True, inplace=False)
    return data

dfs = list()
database = sqlite3.connect(configs["database_db"])
references = database.execute("SELECT serial, identifier FROM molecules").fetchall()
methods = ", ".join([f"'{method}'" for method in configs["method_display"].keys()])
for molecule, identifier in tqdm(references, desc="Benchmark"):
    reference = database.execute("SELECT structure FROM structures WHERE molecule = ? AND type = 'reference'", (molecule,)).fetchone()[0]
    predictions = dict(database.execute(f"SELECT serial, structure FROM structures WHERE molecule = ? AND type IN ({methods})", (molecule,)).fetchall())
    data = evaluate(predictions, reference, configs["score_names"], list(configs["metric_display"].keys()))
    dfs.append(data)

df = pd.concat(dfs, axis='index', ignore_index=True)
df = df.melt(id_vars=["structure"], value_vars=list(configs["metric_display"].keys()), var_name="metric", value_name="value")

structure_method = dict(database.execute("SELECT serial, type FROM structures").fetchall())
structure_molecule = dict(database.execute("SELECT serial, molecule FROM structures").fetchall())
molecule_length = dict(database.execute("SELECT serial, length FROM molecules").fetchall())
df["metric"] = df["metric"].map(configs["metric_display"])
df["molecule"] = df["structure"].map(structure_molecule)
df["length"] = df["molecule"].map(molecule_length)
df["method"] = pd.Categorical(df["structure"].map(structure_method).map(configs["method_display"]), categories=list(configs["method_display"].values()), ordered=True)
df = df[["molecule", "length", "structure", "method", "metric", "value"]]
df = df.sort_values("method")
df.to_csv(configs['output_path'], index=False)
