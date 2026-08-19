import sqlite3
from tqdm import tqdm
import glob
import sys
import json
import logging
import multiprocessing as mp
import subprocess as sp
import os

logger = logging.getLogger("sample")

def concat(sources, target):
    with open(target, "w") as t:
        for source in sources:
            with open(source, "r") as s:
                t.write(s.read())

class Sampler:
    def __init__(self, simrna_binary, simrna_data, simrna_configs, remc_number, energy_percentile, cluster_threshold):
        self.simrna = f"{simrna_binary}/SimRNA"
        self.cluster = f"{simrna_binary}/clustering"
        self.pdbs = f"{simrna_binary}/SimRNA_trafl2pdbs"
        self.configs = simrna_configs

        self.remc_number = remc_number
        self.energy_percentile = energy_percentile
        self.cluster_threshold = cluster_threshold

        sp.run(["ln", "-s", simrna_data, "."], executable="/bin/ln")
        
    def sample(self, args):
        serial, sequence = args
        with open(f"{serial}.fa", "w") as file:
            file.write(sequence)

        # sample trajectory
        logger.debug(f"sampling molecule {serial}")
        sp.run([self.simrna, "-s", f"{serial}.fa", "-o", f"{serial}", "-c", self.configs, "-E", f"{self.remc_number}"], executable=self.simrna, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
        trafl_files = glob.glob(f"{serial}_*.trafl")
        concat(trafl_files, f"{serial}.trafl")
        logger.debug(f"trajectory sampled for molecule {serial}")
        
        # cluster frames
        logger.debug(f"clustering trajectory of molecule {serial}")
        sp.run([self.cluster, f"{serial}.trafl", f"{self.energy_percentile}", f"{self.cluster_threshold}"], executable=self.cluster, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
        cluster_files = glob.glob(f"{serial}_thrs*A_clust*.trafl")
        logger.debug(f"clustered {len(cluster_files)} frames for molecule {serial}")

        # compute energies
        energies = dict()
        for cluster_file in cluster_files:
            with open(cluster_file, "r") as file:
                header = file.readline().split()
                energy = float(header[2])
                energies[cluster_file] = energy
                logger.info(f"molecule {serial}, cluster {cluster_file}, energy={energy}")

        cluster_file = min(energies, key=energies.get)
        topology_file = glob.glob(f"{serial}_*-*.pdb")[0]
        sp.run([self.pdbs, topology_file, cluster_file, "1", "AA"], executable=self.pdbs, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
        prediction_file = glob.glob(f"{serial}_*-*_AA.pdb")[0]
        prediction = open(prediction_file).read()
        logger.debug(f"prediction exported for molecule {serial}")

        # clean up temporary files
        temp_files = glob.glob(f"{serial}_*") + glob.glob(f"{serial}.*")
        sp.run(["rm", *temp_files], executable="/bin/rm")
        logger.debug(f"temporary files cleared for molecule {serial}")
        
        return serial, prediction
    
if __name__ == "__main__":
    configs_json = sys.argv[1]
    configs = json.load(open(configs_json, "r"))

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", logging.INFO), 
        filename=os.environ.get('LOG_FILE', "/dev/null"),
        filemode='w',
        format='[%(asctime)s, %(levelname)s]: %(message)s'
    )

    # get sequences to process
    cursor = sqlite3.connect(configs["database_db"]).cursor()
    cursor.execute("SELECT serial, sequence FROM molecules")
    sequences = cursor.fetchall()

    sampler = Sampler(**configs["sampler_configs"])
    with mp.Pool(configs["num_workers"]) as pool:
        for serial, prediction in tqdm(pool.imap_unordered(sampler.sample, sequences), total=len(sequences), desc="Sample"):
            with open(f"{configs['output_dir']}/{serial}.pdb", "w") as file:
                file.write(prediction)

