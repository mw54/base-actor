import multiprocessing as mp
import subprocess as sp
from tqdm import tqdm

pdb_ids = ['6JQ5', '6OL3', '7ELP', '7MLX', '7QR4', '8DP3', '8K2Z', '8K30', '8TKJ', '9C75', '9CFN', '9E9Q', '9EWW', '9FM4']

def download(pdb_id):
    sp.run(["wget", f"https://files.rcsb.org/download/{pdb_id}.cif", "-O", f"cif/{pdb_id}.cif"], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    return pdb_id

with mp.Pool(24) as pool:
    for _ in tqdm(pool.imap_unordered(download, pdb_ids), total=len(pdb_ids), desc="Download"):
        pass
