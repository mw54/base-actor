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
        positions = self.interface.positions.to(device)
        velocities = self.interface.velocities.to(device)
        state = self.interface.state().to(device)
        metrics = self.interface.metrics()
        logger.info(f"state observed, step={self.steps}/{self.horizon}, terminal={self.terminal}, {str.join(', ', [f'{k}={v:.4g}' for k, v in metrics.items()])}")
        return positions, velocities, state, metrics
    
    def apply(self, action:torch.Tensor):
        forces = self.interface.action(action)
        forces.updateParametersInContext(self.simulation.context)
    
    def update(self):
        self.simulation.step(self.interval)
        self.steps += 1
        self.terminal = (self.steps >= self.horizon)
        snapshot = self.simulation.context.getState(positions=True, velocities=True)
        self.interface = self.context.interface(snapshot)

def main(state_queue, action_queue, data_queue, worker_stop, molecule_serial, source_serial, embedding_serial, source_structure, reference_structure, embedding_tensor, device, formatter_params, simulation_params):
    simulation = Simulation(io.StringIO(source_structure), io.StringIO(reference_structure), io.BytesIO(embedding_tensor), formatter_params, device=device, **simulation_params)
    embedding = simulation.context.embedding.cpu()
    mask = simulation.context.mask.cpu()
    this_positions, this_velocities, this_state, this_metrics = simulation.observe("cpu")
    trajectory = {
        "molecule": molecule_serial,
        "source": source_serial,
        "embedding": embedding_serial,
        "positions": [],
        "velocities": [],
        "metrics": [],
        "states": [],
        "actions": [],
        "rewards": [],
        "values": []
    }

    while not simulation.terminal:
        state_queue.put((embedding, this_state, mask))
        action, value = action_queue.get()

        simulation.apply(action)
        simulation.update()
        next_positions, next_velocities, next_state, next_metrics = simulation.observe("cpu")
        reward = simulation.context.rewards(this_metrics, next_metrics)
        this_metrics = torch.tensor(
            [this_metrics[name] for name in simulation.context.metrics.keys()],
            dtype=torch.float,
            device="cpu",
            requires_grad=False,
        )

        trajectory["positions"].append(this_positions)
        trajectory["velocities"].append(this_velocities)
        trajectory["metrics"].append(this_metrics)
        trajectory["states"].append(this_state)
        trajectory["actions"].append(action)
        trajectory["rewards"].append(reward)
        trajectory["values"].append(value)

        this_positions, this_velocities, this_state, this_metrics = next_positions, next_velocities, next_state, next_metrics

    this_metrics = torch.tensor(
        [this_metrics[name] for name in simulation.context.metrics.keys()],
        dtype=torch.float,
        device="cpu",
        requires_grad=False,
    )
    trajectory["positions"].append(this_positions)
    trajectory["velocities"].append(this_velocities)
    trajectory["metrics"].append(this_metrics)
    trajectory["states"].append(this_state)

    for key in ["positions", "velocities", "metrics", "states", "actions", "rewards", "values"]:
        trajectory[key] = torch.stack(trajectory[key])
    
    data_queue.put(trajectory)
    worker_stop.set()
