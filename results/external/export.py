from tqdm import tqdm
import multiprocessing as mp
import pdbfixer as pf
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import glob
import io
import sqlite3
import torch
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s, %(levelname)s, %(message)s",
    filename=os.environ['LOG_FILE'],
    filemode="w"
)

logger = logging.getLogger("predictions")

input_dir = sys.argv[1]
database_db = sys.argv[2]
output_path = sys.argv[3]

class Processor:
    def __init__(self, database_db, temperature, kappa, friction, timestep, platform):
        self.database_db = database_db
        self.temperature = temperature
        self.kappa = kappa
        self.friction = friction
        self.timestep = timestep
        self.forcefield = ['amber14/RNA.OL3.xml', 'implicit/gbn2.xml']
        self.platform = platform

    def get_key(self, path):
        serial = int(path.split("/")[-1].split(".")[0])
        cursor = sqlite3.connect(self.database_db).cursor()
        cursor.execute("SELECT identifier FROM molecules WHERE serial = ?", (serial,))
        identifier, = cursor.fetchone()
        return f"{identifier}-{serial}"

    def get_reference(self, path):
        serial = int(path.split("/")[-1].split(".")[0])
        cursor = sqlite3.connect(self.database_db).cursor()
        cursor.execute("SELECT structure FROM refs WHERE molecule = ?", (serial,))
        reference, = cursor.fetchone()
        return reference
    
    def model_structure(self, path):
        pdb_file = pf.PDBFixer(path)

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

        # minimize structure
        system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds, implicitSolventKappa=self.kappa/unit.nanometer)
        integrator = mm.LangevinIntegrator(self.temperature*unit.kelvin, self.friction/unit.picosecond, self.timestep*unit.picoseconds)
        platform = mm.Platform.getPlatformByName(self.platform)
        simulation = app.Simulation(modeller.topology, system, integrator, platform)
        simulation.context.setPositions(modeller.positions)
        simulation.minimizeEnergy()
        logger.info(f"minimized structure of {path}")

        # return modeled structure
        positions = simulation.context.getState(getPositions=True).getPositions(asNumpy=True)
        structure = io.StringIO()
        app.PDBFile.writeFile(modeller.topology, positions, structure)
        structure.seek(0)
        positions = torch.tensor(positions.value_in_unit(unit.angstrom), dtype=torch.float, device="cpu", requires_grad=False)

        return structure.getvalue(), positions
        
def worker(path):
    try:
        key = processor.get_key(path)
        reference = processor.get_reference(path)
        prediction, positions = processor.model_structure(path)
        logger.info(f"processed {path} successfully")
        return key, reference, prediction, positions
    except Exception as e:
        logger.error(f"failed to process {path}, {e}")
        return None

if __name__ == "__main__":
    files = glob.glob(f'{input_dir}/*.pdb')
    processor = Processor(database_db, 310, 1.3, 1.0, 0.001, 'CUDA')
    predictions = dict()
    with mp.Pool(4) as pool:
        for args in tqdm(pool.imap_unordered(worker, files), total=len(files), desc="Append"):
            if args is not None:
                key, reference, prediction, positions = args
                predictions[key] = {
                    "reference": reference,
                    "prediction": prediction,
                    "positions": positions
                }

    torch.save(predictions, output_path)
