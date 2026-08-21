import formatter
import torch
import openmm.app as app
import openmm.unit as unit
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from tqdm import tqdm
import sqlite3
import sys
import io
import json

def align(source:torch.Tensor, target:torch.Tensor, weights:torch.Tensor=None): # (B, N, 3), (B, N, 3), (B, N)
    if weights is not None:
        ts = (source * weights[:,:,None]).sum(dim=1, keepdim=True) / weights[:,:,None].sum(dim=1, keepdim=True)
        tt = target.mean(dim=1, keepdim=True)
        covariance = ((source - ts).transpose(1, 2) * weights[:,None,:]) @ (target - tt)
    else:
        ts = source.mean(dim=1, keepdim=True)
        tt = target.mean(dim=1, keepdim=True)
        covariance = (source - ts).transpose(1, 2) @ (target - tt)
    U, S, Vt = torch.linalg.svd(covariance)
    step = torch.eye(3, device=source.device).repeat(source.size(0), 1, 1)
    step[:,2,2] = torch.det(U @ Vt)
    R = U @ step @ Vt
    source = (source - ts) @ R
    target = target - tt
    return source, target

def tica(frames:torch.Tensor, lag_frames:int): # frames: (frames, atoms*3)
    mean = frames.mean(dim=0, keepdim=True)
    frames = frames - mean
    start_frames = frames[:-lag_frames]
    end_frames = frames[lag_frames:]
    S, V = torch.linalg.eigh(start_frames.t() @ end_frames + end_frames.t() @ start_frames)
    V = V[:,torch.argsort(S, descending=True)]
    return V, mean

def meshgrid(starts:torch.Tensor, ends:torch.Tensor, num_samples:int, padding:float):
    starts = starts - padding * (ends - starts)
    ends = ends + padding * (ends - starts)
    pixels = torch.linspace(0.0, 1.0, num_samples, device=starts.device, dtype=torch.float, requires_grad=False)
    axes = torch.lerp(starts, ends, pixels[:,None])
    axes = torch.meshgrid(*[axes[:,i] for i in range(axes.size(1))], indexing="ij")
    grid = torch.stack([axis.flatten() for axis in axes], dim=-1)
    return grid, axes

def metrics(positions:torch.Tensor, context:formatter.Context, metric_name:str):
    positions = positions.to(context.device)
    velocities = torch.zeros_like(positions, device=context.device)
    metrics = list()
    for pos, vel in zip(positions, velocities):
        snapshot = app.Modeller(context.reference.topology, pos.cpu().numpy() * unit.angstrom)
        metric = formatter.Interface(context, snapshot, pos, vel).metrics()[metric_name]
        metrics.append(metric)
    return torch.tensor(metrics, device=context.device, dtype=torch.float, requires_grad=False)

def values(actor_params:dict, critic_params:str, checkpoint_pt:str, positions:torch.Tensor, context:formatter.Context):
    import agent
    actor = agent.Actor(**actor_params).to(context.device)
    critics = agent.Critics(**critic_params).to(context.device)
    state_dict = torch.load(checkpoint_pt, map_location="cpu", weights_only=False)
    actor.load_state_dict(state_dict["actor"])
    critics.load_state_dict(state_dict["critics"])
    embedding = context.embedding[None,:]
    mask = context.mask[None,:]
    positions = positions.to(context.device)
    velocities = torch.zeros_like(positions, device=context.device)
    values = list()
    for pos, vel in zip(positions, velocities):
        state = formatter.Interface(context, None, pos, vel).state()[None,:]
        with torch.no_grad():
            action = actor(embedding, state, mask, stochastic=False)
            value = critics.evaluate(embedding, state, action, mask, sample=None, minimum=False)
        values.append(value)
    return torch.cat(values, dim=0)

def plot(axes:torch.Tensor, landscape:torch.Tensor, trajectory:torch.Tensor, source:torch.Tensor, reference:torch.Tensor, levels:str, label:str, title:str, path:str):
    plt.figure(figsize=(4, 3), dpi=300)
    ct = plt.contourf(*[axis.cpu() for axis in axes], landscape.cpu(), levels=levels, cmap="viridis")
    plt.plot(trajectory[:,0].cpu(), trajectory[:,1].cpu(), color="white", path_effects=[pe.Stroke(linewidth=2, foreground='dimgrey'), pe.Normal()], label="Trajectory")
    plt.scatter(source[:,0].cpu(), source[:,1].cpu(), color="white", edgecolors="dimgrey", linewidth=0.3, marker="^", zorder=3, label="Initialization")
    plt.scatter(reference[:,0].cpu(), reference[:,1].cpu(), color="white", edgecolors="dimgrey", linewidth=0.3, marker="s", zorder=3, label="Reference")
    plt.colorbar(ct, label=label, pad=0.02, shrink=0.8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


configs = json.load(open(sys.argv[1], "r"))
database = sqlite3.connect(configs["database_db"])
molecule_identifier = dict(database.execute("SELECT serial, identifier FROM molecules").fetchall())
trajectories = torch.load(configs["trajectories_pt"], map_location="cpu", weights_only=False)

for trajectory in tqdm(trajectories, desc="Plotting"):
    # load trajectory and reference structures
    identifier = molecule_identifier[trajectory["molecule"]]
    source_structure, = database.execute("SELECT structure FROM structures WHERE serial = ?", (trajectory["source"],)).fetchone()
    reference_structure, = database.execute("SELECT structure FROM structures WHERE molecule = ? AND type = 'reference'", (trajectory["molecule"],)).fetchone()
    embedding_tensor, = database.execute("SELECT embedding FROM embeddings WHERE serial = ?", (trajectory["embedding"],)).fetchone()
    
    source_structure = app.PDBFile(io.StringIO(source_structure))
    reference_structure = app.PDBFile(io.StringIO(reference_structure))
    embedding_tensor = torch.load(io.BytesIO(embedding_tensor), map_location="cpu", weights_only=False)
    reference_structure = formatter.match(reference_structure, source_structure)
    context = formatter.Context(reference_structure, embedding_tensor, **configs["formatter_params"], device=configs["device"])

    source = torch.tensor(source_structure.getPositions(asNumpy=True).value_in_unit(unit.angstrom), device=context.device, dtype=torch.float, requires_grad=False)[None,:]
    reference = torch.tensor(reference_structure.getPositions(asNumpy=True).value_in_unit(unit.angstrom), device=context.device, dtype=torch.float, requires_grad=False)[None,:]
    trajectory = trajectory["positions"].to(context.device)
    source, reference = align(source, reference)
    trajectory, reference = align(trajectory, reference)
    
    # perform tICA
    V, mean = tica(trajectory.flatten(1, 2), configs["lag_frames"])
    trajectory = (trajectory.flatten(1, 2) - mean) @ V[:,:2]
    source = (source.flatten(1, 2) - mean) @ V[:,:2]
    reference = (reference.flatten(1, 2) - mean) @ V[:,:2]

    # get local grid
    mins = torch.min(trajectory.min(dim=0).values, torch.cat([reference, source]).min(dim=0).values)
    maxs = torch.max(trajectory.max(dim=0).values, torch.cat([reference, source]).max(dim=0).values)
    grid, axes = meshgrid(mins, maxs, **configs["meshgrid_params"])
    grid = (grid @ V[:,:2].t() + mean).reshape(grid.size(0), -1, 3)
    
    # compute landscape
    if configs["mode"] == "metrics":
        landscape = metrics(grid, context, configs["metric_name"])
    elif configs["mode"] == "values":
        landscape = values(configs["actor_params"], configs["critic_params"], configs["checkpoint_pt"], grid, context)
    else:
        raise ValueError(f"invalid mode {configs['mode']}")
    landscape = landscape.reshape(axes[0].size(0), axes[0].size(1))

    # plot landscape, trajectory and mark reference
    plot(axes, landscape, trajectory, source, reference, **configs["plot_params"], title=identifier, path=f"{configs['output_dir']}/{configs['mode']}_{identifier}.pdf")
