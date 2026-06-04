import sqlite3
import torch
import subprocess as sp
import numpy as np
from tqdm import tqdm
import io
import sys
import json

def onehot_encode(sequences:dict[str,str]):
    onehot = {'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 'U': [0, 0, 0, 1]}
    encodings = dict()
    for serial, sequence in tqdm(sequences.items(), desc="Onehot"):
        encoding = list()
        for residue in sequence:
            encoding.append(onehot[residue])
        encoding = torch.tensor(encoding, dtype=torch.float32, device="cpu", requires_grad=False)
        encodings[serial] = encoding
    return encodings

def ernie_embed(sequences:dict[str,str], ernie_script:str, checkpoint_pt:str, ernie_args:str, device:int):
    with open("seqs.fa", "w") as file:
        for sequence in sequences.values():
            file.write(sequence + "\n")
    
    sp.run(["python", ernie_script, "--seqs_path=seqs.fa", "--save_path=seqs.npy", f"--ernie_rna_pretrained_checkpoint={checkpoint_pt}", f"--arg_overrides={ernie_args}", f"--device={device}"])
    ernie_embeddings = np.load("seqs.npy")
    sp.run(["rm", "seqs.fa", "seqs.npy"], executable="/bin/rm")

    embeddings = dict()
    for serial, sequence, embedding in zip(sequences.keys(), sequences.values(), ernie_embeddings):
        embedding = torch.tensor(embedding[-1,1:len(sequence)+1,:], dtype=torch.float32, device="cpu", requires_grad=False)
        embeddings[serial] = embedding
    
    return embeddings

if __name__ == "__main__":
    configs = json.load(open(sys.argv[1], "r"))
    conn = sqlite3.connect(configs["database_db"])
    cursor = conn.cursor()
    
    # retrieve sequences to embed
    cursor.execute("SELECT serial, sequence FROM molecules")
    sequences = dict(cursor.fetchall())

    # onehot encode and ERNIE embed
    onehot_encodings = onehot_encode(sequences)
    ernie_embeddings = ernie_embed(sequences, configs["ernie_script"], configs["checkpoint_pt"], configs["ernie_args"], configs["device"])

    # update database
    for serial, onehot_encoding in tqdm(onehot_encodings.items(), desc="Save"):
        buffer = io.BytesIO()
        torch.save(onehot_encoding, buffer)
        onehot_encoding = buffer.getvalue()
        cursor.execute(f"INSERT INTO embeddings (molecule, type, embedding) VALUES (?, ?, ?)", (serial, "onehot", onehot_encoding))

    for serial, ernie_embedding in tqdm(ernie_embeddings.items(), desc="Save"):
        buffer = io.BytesIO()
        torch.save(ernie_embedding, buffer)
        ernie_embedding = buffer.getvalue()
        cursor.execute(f"INSERT INTO embeddings (molecule, type, embedding) VALUES (?, ?, ?)", (serial, "ernie", ernie_embedding))

    conn.commit()
