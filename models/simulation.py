import formatter
import openmm.app as app
import openmm as mm
import openmm.unit as unit
import torch
import logging
import os
import io

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", logging.INFO), 
    filename=os.environ.get('LOG_FILE', "/dev/null"),
    filemode='a',
    format='%(asctime)s, %(levelname)s, %(name)s (%(process)d): %(message)s'
)

logger = logging.getLogger('simulation')

OPENMM_DEVICE = {
    "cuda": "CUDA",
    "cpu": "CPU"
}

class Simulation:
    def __init__(self, source_structure, reference_structure, embedding_tensor, formatter_params, warmup=16384, interval=4096, horizon=1024, temperature=310, kappa=1.3, friction=1.0, timestep=0.001, device='cuda:0'):
        source_structure = app.PDBFile(source_structure)
        reference_structure = app.PDBFile(reference_structure)
        embedding_tensor = torch.load(embedding_tensor, map_location="cpu", weights_only=False)

        # setup formatter
        reference_structure = formatter.match(reference_structure, source_structure)
        self.context = formatter.Context(reference_structure, embedding_tensor, device=device, **formatter_params)
        
        # setup simulation
        forcefield = app.ForceField('amber14/RNA.OL3.xml', 'implicit/gbn2.xml')
        integrator = mm.LangevinIntegrator(temperature*unit.kelvin, friction/unit.picosecond, timestep*unit.picoseconds)
        system = forcefield.createSystem(source_structure.topology, constraints=app.HBonds, implicitSolventKappa=kappa/unit.nanometer)
        system.addForce(self.context.forces)
        if len(device.split(":")) > 1:
            platform = mm.Platform.getPlatformByName(OPENMM_DEVICE[device.split(":")[0]])
            platform.setPropertyDefaultValue("DeviceIndex", device.split(":")[1])
        else:
            platform = mm.Platform.getPlatformByName(OPENMM_DEVICE[device])

        # initialize and warmup simulation
        self.simulation = app.Simulation(source_structure.topology, system, integrator, platform)
        self.simulation.context.setPositions(source_structure.positions)
        self.simulation.minimizeEnergy()
        logger.info("warming up simulation")
        self.simulation.step(warmup)
        logger.info("simulation warmed up")

        # register parameters
        self.interval = interval
        self.horizon = horizon
        self.steps = 0
        self.terminal = False
        
        # initialize internal states
        snapshot = self.simulation.context.getState(positions=True, velocities=True)
        self.interface = self.context.interface(snapshot)

    def observe(self, device:str):
        state = self.interface.state().to(device)
        metrics = self.interface.metrics()
        logger.info(f"state observed, step={self.steps}/{self.horizon}, terminal={self.terminal}, {str.join(', ', [f'{k}={v:.4g}' for k, v in metrics.items()])}")
        return state, metrics
    
    def apply(self, action:torch.Tensor):
        forces = self.interface.action(action)
        forces.updateParametersInContext(self.simulation.context)
    
    def update(self):
        self.simulation.step(self.interval)
        self.steps += 1
        self.terminal = (self.steps >= self.horizon)
        snapshot = self.simulation.context.getState(positions=True, velocities=True)
        self.interface = self.context.interface(snapshot)

def main(state_queue, action_queue, data_queue, worker_stop, source_structure, reference_structure, embedding_tensor, device, formatter_params, simulation_params):
    try:
        simulation = Simulation(io.StringIO(source_structure), io.StringIO(reference_structure), io.BytesIO(embedding_tensor), formatter_params, device=device, **simulation_params)
        embedding = simulation.context.embedding.cpu()
        mask = simulation.context.mask.cpu()
        this_state, this_metrics = simulation.observe("cpu")
        initialized = True
    except Exception as error:
        logger.error(f"initialization failed, {error}")
        initialized = False
    while initialized and (not simulation.terminal):
        state_queue.put((embedding, this_state, mask))
        action = action_queue.get()
        try:
            simulation.apply(action)
            simulation.update()
            next_state, next_metrics = simulation.observe("cpu")
            rewards = simulation.context.rewards(this_metrics, next_metrics)
            transition = {
                "embedding": embedding,
                "mask": mask, 
                "this_state": this_state,
                "next_state": next_state,
                "action": action, 
                "reward": rewards
            }
            data_queue.put(transition)
            this_state, this_metrics = next_state, next_metrics
        except Exception as error:
            logger.error(f"update failed, {error}")
            break
    worker_stop.set()
