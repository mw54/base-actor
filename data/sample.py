import sqlite3
from tqdm import tqdm
import glob
import os
import io
import sys
import json
import logging
import multiprocessing as mp
import subprocess as sp
import openmm.app as app
import openmm as mm
import openmm.unit as unit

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
        
    def sample(self, serial, sequence):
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

        # export frames
        for cluster_file in cluster_files:
            topology_file = glob.glob(f"{serial}_*-*.pdb")[0]
            sp.run([self.pdbs, topology_file, cluster_file, "1", "AA"], executable=self.pdbs, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
        frame_files = glob.glob(f"{serial}_*-*_AA.pdb")
        frames = [io.StringIO(open(frame_file).read()) for frame_file in frame_files]
        logger.debug(f"cluster center frames exported for molecule {serial}")

        # clean up temporary files
        temp_files = glob.glob(f"{serial}_*") + glob.glob(f"{serial}.*")
        sp.run(["rm", *temp_files], executable="/bin/rm")
        logger.debug(f"temporary files cleared for molecule {serial}")
        
        return frames

class Simulator:
    def __init__(self, temperature, kappa, friction, timestep, platform, iterations):
        self.temperature = temperature * unit.kelvin
        self.friction = friction / unit.picosecond
        self.timestep = timestep * unit.picosecond
        self.kappa = kappa / unit.nanometer
        self.forcefield = ['amber14/RNA.OL3.xml', 'implicit/gbn2.xml']
        self.platform = platform
        self.iterations = iterations

    def model(self, frame):
        pdb = app.PDBFile(frame)
        modeller = app.Modeller(pdb.topology, pdb.positions)

        # remove 5' phosphate
        five_phos = list()
        for chain in modeller.topology.chains():
            for atom in next(chain.residues()).atoms():
                if atom.name in {"P", "OP1", "OP2"}:
                    five_phos.append(atom)
        modeller.delete(five_phos)

        # add hydrogen atoms
        forcefield = app.ForceField(*self.forcefield)
        modeller.addHydrogens(forcefield)

        frame = io.StringIO()
        app.PDBFile.writeFile(modeller.topology, modeller.positions, frame, keepIds=True)
        frame.seek(0)
        return frame

    def simulate(self, frame):
        pdb = app.PDBFile(frame)
        forcefield = app.ForceField(*self.forcefield)
        system = forcefield.createSystem(pdb.topology, constraints=app.HBonds, implicitSolventKappa=self.kappa)
        integrator = mm.LangevinIntegrator(self.temperature, self.friction, self.timestep)
        platform = mm.Platform.getPlatform(self.platform)
        simulation = app.Simulation(pdb.topology, system, integrator, platform)
        simulation.context.setPositions(pdb.positions)
        simulation.minimizeEnergy()
        simulation.step(self.iterations)
        positions = simulation.context.getState(positions=True).getPositions()
        frame = io.StringIO()
        app.PDBFile.writeFile(pdb.topology, positions, frame, keepIds=True)
        frame.seek(0)
        return frame

class Worker:
    def __init__(self, sampler_configs, simulator_configs):
        self.sampler = Sampler(**sampler_configs)
        self.simulator = Simulator(**simulator_configs)

    def process(self, args):
        serial, sequence = args
        try:
            clusters = self.sampler.sample(serial, sequence)
            logger.info(f"sampled {len(clusters)} clusters for molecule {serial}")
        except:
            clusters = list()
            logger.warning(f"sampling failed for molecule {serial}")
        frames = list()
        for cluster in clusters:
            try:
                cluster = self.simulator.model(cluster)
                frame = self.simulator.simulate(cluster)
                frames.append(frame)
            except:
                logger.warning(f"simulation failed for a frame of molecule {serial}")
        logger.info(f"simulated {len(frames)} frames of molecule {serial}")
        return serial, frames
    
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
    conn = sqlite3.connect(configs["database_db"])
    cursor = conn.cursor()
    cursor.execute("SELECT serial, sequence FROM molecules")
    sequences = dict(cursor.fetchall())

    cursor.execute("SELECT molecule FROM structures WHERE type = ?", (configs["structure_type"]))
    existing = [k[0] for k in cursor.fetchall()]
    sequences = {k: v for k, v in sequences.items() if k not in existing}

    # initialize objects
    worker = Worker(configs["sampler_configs"], configs["simulator_configs"])

    with mp.Pool(configs["num_workers"]) as pool:
        for serial, frames in tqdm(pool.imap_unordered(worker.process, sequences.items()), total=len(sequences), desc="Sample"):
            for frame in frames:
                cursor.execute(f"INSERT INTO structures (molecule, type, structure) VALUES (?, ?, ?)", (serial, configs["structure_type"], frame.getvalue()))
            conn.commit()

