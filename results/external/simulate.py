import sqlite3
from tqdm import tqdm
import openmm.unit as unit
import openmm.app as app
import openmm as mm
import sys
import json
import logging
import multiprocessing as mp
import io
import os

logger = logging.getLogger("simulate")

OPENMM_DEVICE = {
    "cuda": "CUDA",
    "cpu": "CPU"
}

class Simulator:
    def __init__(self, warmup=4096, iterations=256, interval=1024, temperature=310, kappa=1.3, friction=1.0, timestep=0.001, device='cuda:0'):
        self.interval = interval
        self.warmup = warmup
        self.iterations = iterations
        self.temperature = temperature * unit.kelvin
        self.friction = friction / unit.picosecond
        self.timestep = timestep * unit.picosecond
        self.kappa = kappa / unit.nanometer
        self.forcefield = ['amber14/RNA.OL3.xml', 'implicit/gbn2.xml']
        self.device = device

    def simulate(self, args):
        serial, structure = args
        structure = app.PDBFile(io.StringIO(structure))

        # setup simulation
        forcefield = app.ForceField(*self.forcefield)
        integrator = mm.LangevinIntegrator(self.temperature, self.friction, self.timestep)
        system = forcefield.createSystem(structure.topology, constraints=app.HBonds, implicitSolventKappa=self.kappa)
        if len(self.device.split(":")) > 1:
            platform = mm.Platform.getPlatformByName(OPENMM_DEVICE[self.device.split(":")[0]])
            platform.setPropertyDefaultValue("DeviceIndex", self.device.split(":")[1])
        else:
            platform = mm.Platform.getPlatformByName(OPENMM_DEVICE[self.device])

        # initialize and warmup simulation
        simulation = app.Simulation(structure.topology, system, integrator, platform)
        simulation.context.setPositions(structure.positions)
        simulation.minimizeEnergy()
        simulation.step(self.warmup)

        # run simulation
        trajectory = list()
        for i in range(self.iterations):
            simulation.step(self.interval)
            state = simulation.context.getState(positions=True)
            trajectory.append(state.getPositions(asNumpy=True))
        
        # save prediction and trajectory
        prediction_buffer = io.StringIO()
        trajectory_buffer = io.BytesIO()
        app.PDBFile.writeFile(structure.topology, trajectory[-1], prediction_buffer, keepIds=True)
        trajectory_dcd = app.DCDFile(trajectory_buffer, structure.topology, self.timestep, self.warmup, self.interval)
        for frame in trajectory:
            trajectory_dcd.writeModel(frame)
        
        prediction = prediction_buffer.getvalue()
        trajectory = trajectory_buffer.getvalue()
        
        return serial, prediction, trajectory

if __name__ == "__main__":
    configs_json = sys.argv[1]
    configs = json.load(open(configs_json, "r"))

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", logging.INFO), 
        filename=os.environ.get('LOG_FILE', "/dev/null"),
        filemode='w',
        format='[%(asctime)s, %(levelname)s]: %(message)s'
    )

    # get structures to process
    cursor = sqlite3.connect(configs["database_db"]).cursor()
    cursor.execute("SELECT molecule, structure FROM structures WHERE type = ?", (configs["structure_type"],))
    structures = cursor.fetchall()

    simulator = Simulator(**configs["simulator_configs"])
    with mp.Pool(configs["num_workers"]) as pool:
        for serial, prediction, trajectory in tqdm(pool.imap_unordered(simulator.simulate, structures), total=len(structures), desc="Simulate"):
            with open(f"{configs['output_dir']}/{serial}.pdb", "w") as file:
                file.write(prediction)
            with open(f"{configs['output_dir']}/{serial}.dcd", "wb") as file:
                file.write(trajectory)
