from tqdm import tqdm
import multiprocessing as mp
import pdbfixer as pf
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import glob
import io
import sys
import sqlite3
import logging
import os

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", logging.INFO), 
    filename=os.environ.get('LOG_FILE', "/dev/null"),
    format="%(asctime)s, %(levelname)s, %(message)s",
    filemode="w"
)

logger = logging.getLogger("append")

class Processor:
    def __init__(self, temperature, kappa, friction, timestep, platform):
        self.temperature = temperature * unit.kelvin
        self.kappa = kappa / unit.nanometer
        self.friction = friction / unit.picosecond
        self.timestep = timestep * unit.picoseconds
        self.forcefield = ['amber14/RNA.OL3.xml', 'implicit/gbn2.xml']
        self.platform = platform

    def model_structure(self, path):
        pdb_file = pf.PDBFixer(path)
        logger.debug(f"loaded {path} into modeller")

        # remove all chains except A
        chains = [chain.id for chain in pdb_file.topology.chains() if chain.id != 'A']
        pdb_file.removeChains(chainIds=chains)
        logger.info(f"removed non-A chains from {path}, chains={chains}")

        # fix structure
        pdb_file.findMissingResidues()
        pdb_file.findNonstandardResidues()
        logger.debug(f"checking nonstandard residues in {path}, residues={pdb_file.nonstandardResidues}")
        pdb_file.replaceNonstandardResidues()
        pdb_file.removeHeterogens(False)
        pdb_file.findMissingAtoms()
        logger.debug(f"checking missing atoms in {path}, residues={pdb_file.missingResidues}, atoms={pdb_file.missingAtoms}, terminals={pdb_file.missingTerminals}")
        pdb_file.addMissingAtoms()
        logger.info(f"fixed structure of {path}, modified={[(residue.residueName, residue.standardName) for residue in pdb_file.modifiedResidues]}")

        modeller = app.Modeller(pdb_file.topology, pdb_file.positions)

        # remove 5' phosphate
        five_phos = list()
        for chain in modeller.topology.chains():
            for atom in next(chain.residues()).atoms():
                if atom.name in {"P", "OP1", "OP2", "OP3"}:
                    five_phos.append(atom)
        modeller.delete(five_phos)
        logger.info(f"removed 5' phosphate from {path}, atoms={[atom.name for atom in five_phos]}")

        # add hydrogen atoms
        forcefield = app.ForceField(*self.forcefield)
        modeller.addHydrogens(forcefield)
        logger.debug(f"added hydrogens to {path}")

        # remove insertion codes
        for residue in modeller.topology.residues():
            residue.insertionCode = ' '
        logger.info(f"removed insertion codes from {path}")

        # minimize structure
        system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds, implicitSolventKappa=self.kappa)
        integrator = mm.LangevinIntegrator(self.temperature, self.friction, self.timestep)
        platform = mm.Platform.getPlatformByName(self.platform)
        simulation = app.Simulation(modeller.topology, system, integrator, platform)
        simulation.context.setPositions(modeller.positions)
        simulation.minimizeEnergy()
        logger.info(f"minimized structure of {path}")

        # return modeled structure
        positions = simulation.context.getState(getPositions=True).getPositions()
        structure = io.StringIO()
        app.PDBFile.writeFile(modeller.topology, positions, structure)
        structure.seek(0)

        return structure
        
def worker(path):
    try:
        serial = int(path.split("/")[-1].split(".")[0])
        structure = processor.model_structure(path)
        logger.info(f"processed {path} successfully")
        return serial, structure.getvalue()
    except Exception as e:
        logger.error(f"failed to process {path}, {e}")
        return None

if __name__ == "__main__":
    input_files = sys.argv[1]
    database_db = sys.argv[2]
    structure_type = sys.argv[3]
    num_workers = int(sys.argv[4])
    files = glob.glob(input_files)
    processor = Processor(310, 1.3, 1.0, 0.001, 'CUDA')
    conn = sqlite3.connect(database_db)
    cursor = conn.cursor()
    with mp.Pool(num_workers) as pool:
        for args in tqdm(pool.imap_unordered(worker, files), total=len(files), desc="Append"):
            if args is not None:
                serial, structure = args
                cursor.execute("INSERT INTO structures (molecule, type, structure) VALUES (?, ?, ?)", (serial, structure_type, structure))

    conn.commit()
