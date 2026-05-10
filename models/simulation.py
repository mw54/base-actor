import formatter
import openmm.app as app
import openmm as mm
import openmm.unit as unit
import torch
import logging
import os
import io

logging.basicConfig(
    level=os.environ["LOG_LEVEL"], 
    filename=os.environ["LOG_FILE"],
    filemode='a',
    format='%(asctime)s, %(levelname)s, %(name)s (%(process)d): %(message)s'
)

logger = logging.getLogger('simulation')

class Simulation:
    def __init__(self, pdb_file, ref_file, embedding, formatter_params, warmup=16384, interval=4096, horizon=1024, temperature=310, kappa=0.13, friction=1.0, timestep=0.001, device='CUDA:0'):
        pdb_file = app.PDBFile(pdb_file)
        ref_file = app.PDBFile(ref_file)
        embedding = torch.load(embedding, map_location="cpu", weights_only=False)

        # setup formatter
        ref_file = formatter.match(ref_file, pdb_file)
        self.context = formatter.Context(ref_file, embedding, **formatter_params)
        
        # setup simulation
        forcefield = app.ForceField('amber14/RNA.OL3.xml', 'implicit/gbn2.xml')
        integrator = mm.LangevinIntegrator(temperature*unit.kelvin, friction/unit.picosecond, timestep*unit.picoseconds)
        system = forcefield.createSystem(pdb_file.topology, constraints=app.HBonds, implicitSolventKappa=kappa/unit.angstrom)
        system.addForce(self.context.forces)
        if len(device.split(":")) > 1:
            platform = mm.Platform.getPlatformByName(device.split(":")[0])
            platform.setPropertyDefaultValue("DeviceIndex", device.split(":")[1])
        else:
            platform = mm.Platform.getPlatformByName(device)

        # initialize and warmup simulation
        self.simulation = app.Simulation(pdb_file.topology, system, integrator, platform)
        self.simulation.context.setPositions(pdb_file.positions)
        self.simulation.minimizeEnergy()
        logger.info("warming up simulation")
        self.simulation.step(warmup)
        logger.info("simulation warmed up")

        # register parameters
        self.interval = interval
        self.horizon = horizon
        self.steps = 0
        self.terminal = False
        self.interface = None
        self.state = None
        self.metrics = None
        
        # initialize internal states
        try:
            self.update()
        except Exception as e:
            logger.error(e)
            self.terminal = True

    def observe(self):
        return self.interface.state()
    
    def apply(self, action:torch.Tensor):
        forces = self.interface.action(action)
        forces.updateParametersInContext(self.simulation.context)
    
    def update(self):
        self.simulation.step(self.interval)
        self.steps += 1
        self.terminal = (self.steps >= self.horizon)
        snapshot = self.simulation.context.getState(positions=True, velocities=True)
        self.interface = self.context.interface(snapshot)
        self.state = self.interface.state()
        self.metrics = self.interface.metrics()
        logger.info(f"state updated, step={self.steps}/{self.horizon}, terminal={self.terminal}")
        
    
    def evaluate(self, next_metrics:dict, this_metrics:dict):
        rewards = torch.tensor([
            this_metrics["RMSD"] - next_metrics["RMSD"],
            next_metrics["lDDT"] - this_metrics["lDDT"],
            next_metrics["TM-Score"] - this_metrics["TM-Score"],
            this_metrics["eRMSD"] - next_metrics["eRMSD"],
            next_metrics["INF"] - this_metrics["INF"],
            this_metrics["DI"] - next_metrics["DI"],
            this_metrics["MCQ"] - next_metrics["MCQ"]
        ], dtype=torch.float, requires_grad=False)
        logger.info(f"state evaluated, RMSD={next_metrics['RMSD']:.4f}, lDDT={next_metrics['lDDT']:.4f}, TM-score={next_metrics['TM-Score']:.4f}, eRMSD={next_metrics['eRMSD']:.4f}, INF={next_metrics['INF']:.4f}, DI={next_metrics['DI']:.4f}, MCQ={next_metrics['MCQ']:.4f}")
        return rewards
    
    def step(self, action:torch.Tensor, data_queue):
        try:
            this_state = self.state
            this_metrics = self.metrics
            self.apply(action)
            self.update()
            next_state = self.state
            next_metrics = self.metrics
            rewards = self.evaluate(next_metrics, this_metrics)
            
            transition = {
                "embedding": self.context.embedding.cpu(),
                "this_state": this_state.cpu(),
                "action": action.cpu(), 
                "next_state": next_state.cpu(), 
                "mask": self.context.mask.cpu(), 
                "reward": rewards.cpu()
            }

            data_queue.put(transition)

        except Exception as e:
            logger.error(e)
            self.terminal = True


def main(state_queue, action_queue, data_queue, worker_stop, pdb_file, ref_file, embedding, simulation_params):
    simulation = Simulation(io.StringIO(pdb_file), io.StringIO(ref_file), io.BytesIO(embedding), **simulation_params)
    embedding = simulation.context.embedding.cpu()
    mask = simulation.context.mask.cpu()
    while not simulation.terminal:
        state = simulation.observe().cpu()
        state_queue.put((embedding, state, mask))
        action = action_queue.get(block=True)
        simulation.step(action, data_queue)
    worker_stop.set()
