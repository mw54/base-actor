import sys
import os
import pandas as pd
import multiprocessing as mp
import torch
import tempfile
from rnadvisor.rnadvisor_cli import RNAdvisorCLI
import json
from tqdm import tqdm

configs = json.load(open(sys.argv[1], "r"))

def evaluate(args):
    serial, pdb_file, ref_file, scores, columns = args
    with tempfile.TemporaryDirectory() as pred_dir, tempfile.NamedTemporaryFile("w", suffix=".pdb") as reference:
        reference.write(ref_file)
        reference.flush()
        prediction = open(f"{pred_dir}/prediction.pdb", "w")
        prediction.write(pdb_file)
        prediction.flush()
        cli = RNAdvisorCLI(pred_dir, scores, "/dev/null", reference.name, verbose=0)
        scores, _ = cli.predict()
    scores = scores.to_dict()
    scores = [scores[c]["prediction.pdb"] for c in columns]
    return serial, scores

df = {"model": list(), "serial": list(), "score": list(), "value": list()}
with mp.Pool(configs["num_workers"]) as pool:
    for model_name, predictions_pt in tqdm(configs["predictions"].items(), total=len(configs["predictions"]), desc="Benchmark"):
        predictions = torch.load(predictions_pt, map_location="cpu", weights_only=False)
        tasks = [(serial, prediction["prediction"], prediction["reference"], configs["score_names"], configs["score_columns"]) for serial, prediction in predictions.items()]
        for serial, scores in pool.map(evaluate, tasks):
            for display_name, score in zip(configs["display_names"], scores):
                df["model"].append(model_name)
                df["serial"].append(serial)
                df["score"].append(display_name)
                df["value"].append(score)

df = pd.DataFrame(df)
df.to_csv(configs['output_path'], index=False)
