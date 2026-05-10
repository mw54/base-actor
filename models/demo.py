import formatter
import agent
import openmm.app as app
import openmm as mm
import openmm.unit as unit
from tqdm import tqdm
import torch
import json
import sys

class Simulation:
    def __init__(self, pdb_file, ref_file, embedding, formatter_params, report_interval, report_basepath, warmup_steps=16384, action_interval=1024, temperature=310, kappa=0.13, friction=1.0, timestep=0.001, device='CUDA:0'):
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

        # set up reporters
        csv_reporter = app.StateDataReporter(
            file=f"{report_basepath}.csv", 
            reportInterval=report_interval,
            step=True, 
            time=True, 
            potentialEnergy=True, 
            kineticEnergy=True,
            totalEnergy=True,
            temperature=True,
        )
        dcd_reporter = app.DCDReporter(
            file=f"{report_basepath}.dcd", 
            reportInterval=report_interval,
        )

        # initialize and warmup simulation
        self.simulation = app.Simulation(pdb_file.topology, system, integrator, platform)
        self.simulation.context.setPositions(pdb_file.positions)
        self.simulation.minimizeEnergy()
        self.simulation.reporters.extend([csv_reporter, dcd_reporter])
        self.simulation.step(warmup_steps)

        # register parameters
        self.interval = action_interval
        self.interface = None # state action processor containing next state
        
        # initialize internal states
        self.update()

    def observe(self):
        return self.interface.state()
    
    def apply(self, action:torch.Tensor):
        forces = self.interface.action(action)
        forces.updateParametersInContext(self.simulation.context)

    def update(self):
        self.simulation.step(self.interval)
        snapshot = self.simulation.context.getState(positions=True, velocities=True)
        self.interface = self.context.interface(snapshot)


def main(simulation:Simulation, actor:torch.nn.Module, iterations, device):
    embedding = simulation.context.embedding.to(device)
    mask = simulation.context.mask.to(device)
    actor = actor.to(device)
    for _ in tqdm(range(iterations)):
        state = simulation.observe().to(device)
        with torch.no_grad():
            action = actor(embedding[None,:], state[None,:], mask[None,:])[0,:]
        simulation.apply(action)
        simulation.update()

if __name__ == "__main__":
    configs = json.load(open(sys.argv[1], "r"))
    data = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    actor = agent.Actor(**configs['actor_params'], stochastic=False)
    actor.load_state_dict(data, strict=False)
    simulation = Simulation(**configs["simulation_params"])
    main(simulation, actor, configs["iterations"], configs["device"])
