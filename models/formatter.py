import torch
import torch.nn.functional as F
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import barnaba
import ost.io
import ost.mol.alg.lddt
import logging
import tempfile
import subprocess as sp
import io
import os
import math

logging.basicConfig(
    level=os.environ["LOG_LEVEL"], 
    filename=os.environ["LOG_FILE"],
    filemode='a',
    format='%(asctime)s, %(levelname)s, %(name)s (%(process)d): %(message)s'
)

logger = logging.getLogger('formatter')

EXTERNAL_FORCE_GROUP = 1

RESIDUES = {
    "A": {
        "phosphate": ["P", "OP1", "OP2"],
        "ribose": ["C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "HO2'", "HO3'", "HO5'", "H1'", "H2'", "H3'", "H4'", "H5'", "H5''"],
        "base": ["N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9", "H2", "H61", "H62", "H8"],
        "heavy": ["P", "OP1", "OP2", "C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"]
    },
    "C": {
        "phosphate": ["P", "OP1", "OP2"],
        "ribose": ["C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "HO2'", "HO3'", "HO5'", "H1'", "H2'", "H3'", "H4'", "H5'", "H5''"],
        "base": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6", "H41", "H42", "H5", "H6"],
        "heavy": ["P", "OP1", "OP2", "C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"]
    },
    "G": {
        "phosphate": ["P", "OP1", "OP2"],
        "ribose": ["C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "HO2'", "HO3'", "HO5'", "H1'", "H2'", "H3'", "H4'", "H5'", "H5''"],
        "base": ["N1", "C2", "N2", "N3", "C4", "C5", "C6", "O6", "N7", "C8", "N9", "H1", "H21", "H22", "H8"],
        "heavy": ["P", "OP1", "OP2", "C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "N1", "C2", "N2", "N3", "C4", "C5", "C6", "O6", "N7", "C8", "N9"]
    },
    "U": {
        "phosphate": ["P", "OP1", "OP2"],
        "ribose": ["C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "HO2'", "HO3'", "HO5'", "H1'", "H2'", "H3'", "H4'", "H5'", "H5''"],
        "base": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6", "H5", "H6", "H3"],
        "heavy": ["P", "OP1", "OP2", "C1'", "C2'", "C3'", "C4'", "C5'", "O5'", "O4'", "O3'", "O2'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"]
    }
}

FRAMES = {
    "phosphate": {
        "centroid": ["P"],
        "plane": ["OP1", "P", "OP2"], # points 5' to 3' direction
        "axis": ["OP1", "OP2"]
    },
    "ribose": {
        "centroid": ["C1'", "C2'", "C3'", "C4'", "O4'"],
        "plane": ["O4'", "C4'", "C3'", "C2'", "C1'"], # approximate plane using Newell's method, counter-clockwise
        "axis": ["C1'"]
    },
    "base": {
        "centroid": ["N1", "C2", "N3", "C4", "C5", "C6"],
        "plane": ["N1", "C2", "N3", "C4", "C5", "C6"], # order matters
        "axis": ["C2"]
    }
}

def match(source:app.PDBFile, target:app.PDBFile): # match the order of atoms in source to target
    source_atoms = {(atom.residue.chain.id, atom.residue.id, atom.name): atom.index for atom in source.topology.atoms()}
    target_atoms = {(atom.residue.chain.id, atom.residue.id, atom.name): atom.index for atom in target.topology.atoms()}
    assert source_atoms.keys() == target_atoms.keys(), "Source and target PDB files must have the same set of atoms."
    indices = [source_atoms[key] for key in target_atoms.keys()]
    positions = source.positions.value_in_unit(unit.angstrom)
    positions = [positions[i] for i in indices] * unit.angstrom
    buffer = io.StringIO()
    app.PDBFile.writeFile(target.topology, positions, file=buffer)
    buffer.seek(0)
    normalized = app.PDBFile(buffer)
    return normalized

def logarithm(R:torch.Tensor, eps:float=1e-3): # R: (N, 3, 3) row major active rotation matrices, convert to rotation vectors
    theta = torch.atan2(((R[:,0,1] - R[:,1,0])**2 + (R[:,0,2] - R[:,2,0])**2 + (R[:,1,2] - R[:,2,1])**2).sqrt(), R[:,0,0] + R[:,1,1] + R[:,2,2] - 1)
    A = torch.where(theta.abs() > eps, theta / (2 * torch.sin(theta)), 1 / 2 + theta**2 / 12)
    K = (R + torch.eye(3, device=R.device)[None,:,:]) / 2
    k = torch.gather(K, dim=-2, index=K.diagonal(dim1=-2, dim2=-1).argmax(dim=-1)[:,None,None].expand(-1, 1, 3))[:,0]
    u = torch.where(
        (theta.abs() < torch.pi - eps)[:,None],
        torch.stack([R[:,1,2] - R[:,2,1], R[:,2,0] - R[:,0,2], R[:,0,1] - R[:,1,0]], dim=-1),
        F.normalize(k, p=2, dim=-1)
    )
    r = u * torch.where((theta.abs() < torch.pi - eps), A, theta)[:,None]
    return r

def exponential(r:torch.Tensor, eps:float=1e-3): # r: (N, 3) rotation vectors, convert to row major rotation matrices
    theta = r.norm(p=2, dim=-1, keepdim=True)
    u = torch.where(theta > eps, r / theta, torch.zeros_like(r))
    K = torch.stack([
        torch.stack([torch.zeros_like(u[:,0]), u[:,2], -u[:,1]], dim=-1),
        torch.stack([-u[:,2], torch.zeros_like(u[:,1]), u[:,0]], dim=-1),
        torch.stack([u[:,1], -u[:,0], torch.zeros_like(u[:,2])], dim=-1)
    ], dim=-2)  # (N, 3, 3)
    R = torch.eye(3, device=r.device)[None,:,:] + torch.sin(theta)[:,:,None] * K + (1 - torch.cos(theta))[:,:,None] * (K @ K)
    return R

def rmsd(prediction_path:str, reference_path:str):
    RMSD = barnaba.rmsd(reference_path, prediction_path).item() * 10.0 # convert to angstrom
    return RMSD

def lddt(prediction_path:str, reference_path:str, radius:float=15.0, thresholds:list=[1.0, 2.0, 4.0, 6.0]):
    prediction = ost.io.LoadPDB(prediction_path).Select("rname=A,U,G,C")
    reference = ost.io.LoadPDB(reference_path).Select("rname=A,U,G,C")
    scorer = ost.mol.alg.lddt.lDDTScorer(reference, inclusion_radius=radius)
    lDDT, _ = scorer.lDDT(prediction, thresholds=thresholds)
    return lDDT

def tm_score(prediction_path:str, reference_path:str):
    output = sp.run(["USalign", prediction_path, reference_path, "-mol", "RNA", "-TMscore", "1", "-outfmt", "2"], capture_output=True, text=True, check=True).stdout
    TM_score = float(output.split('\n')[1].split('\t')[2])
    return TM_score

def ermsd(prediction_path:str, reference_path:str):
    eRMSD = barnaba.ermsd(reference_path, prediction_path).item()
    return eRMSD

def inf(prediction_path:str, reference_path:str, RMSD:float, eps:float=1e-3):
    prediction_stacks, prediction_pairs, _ = barnaba.annotate(prediction_path)
    reference_stacks, reference_pairs, _ = barnaba.annotate(reference_path)
    prediction = {
        (residue[0], residue[1], interaction) 
        for residue, interaction in zip(
            prediction_pairs[0][0] + prediction_stacks[0][0],
            prediction_pairs[0][1] + prediction_stacks[0][1]
        )
    }
    reference = {
        (residue[0], residue[1], interaction) 
        for residue, interaction in zip(
            reference_pairs[0][0] + reference_stacks[0][0],
            reference_pairs[0][1] + reference_stacks[0][1]
        )
    }
    TP = set.intersection(prediction, reference)
    FP = prediction - reference
    FN = reference - prediction
    PPV = len(TP) / max(len(TP) + len(FP), eps)
    STY = len(TP) / max(len(TP) + len(FN), eps)
    INF = (PPV * STY)**0.5
    DI = RMSD / max(INF, eps)
    LD = RMSD * (1 - math.log(max(INF, eps)))
    return INF, DI, LD

def mcq(prediction_path:str, reference_path:str, directory:str, mcq_local:str="/home/wentao/rl/packages/mcq4structures/mcq-cli/mcq-local"):
    output = sp.run([mcq_local, "-d", directory, "-t", reference_path, prediction_path], capture_output=True, text=True, check=True).stdout
    MCQ = float(output.split("\n")[0].split(" ")[1])
    return MCQ

class Context:
    def __init__(self, reference:app.PDBFile, embedding:torch.Tensor, metrics:dict[str,bool]={"RMSD": -1, "lDDT": 1, "TM-score": 1, "eRMSD": -1, "INF": 1, "MCQ": -1, "DI": -1, "LD": -1}, scale:float=24.0, max_len:int=96, device:str="cpu"):        
        self.atoms = {"phosphate": list(), "ribose": list(), "base": list(), "heavy": list()}
        self.frames = {"phosphate": {"centroid": list(), "plane": list(), "axis": list()}, "ribose": {"centroid": list(), "plane": list(), "axis": list()}, "base": {"centroid": list(), "plane": list(), "axis": list()}}
        for chain in reference.topology.chains():
            for residue in chain.residues():
                atom_map = {atom.name: atom.index for atom in residue.atoms()}
                for key, val in RESIDUES[residue.name].items():
                    self.atoms[key].append([atom_map[name] for name in val if name in atom_map])
                for group, frame in FRAMES.items():
                    for key, val in frame.items():
                        self.frames[group][key].append([atom_map[name] if name in atom_map else -1 for name in val]) # position -1 is padded for absent data
        self.indices = {key: torch.tensor([j for i in self.atoms[key] for j in i], dtype=torch.long, device=device, requires_grad=False) for key in self.atoms}
        self.lengths = {key: torch.tensor([len(i) for i in self.atoms[key]], dtype=torch.long, device=device, requires_grad=False) for key in self.atoms}
        self.residues = {key: torch.repeat_interleave(val) for key, val in self.lengths.items()}

        self.forces = mm.CustomExternalForce('-fx * x - fy * y - fz * z')
        self.forces.addPerParticleParameter('fx')
        self.forces.addPerParticleParameter('fy')
        self.forces.addPerParticleParameter('fz')
        self.forces.setForceGroup(EXTERNAL_FORCE_GROUP)
        self.terms = {"phosphate": {"term": list(), "atom": list(), "residue": list()}, "ribose": {"term": list(), "atom": list(), "residue": list()}, "base": {"term": list(), "atom": list(), "residue": list()}}
        for key in self.terms.keys():
            for residue_index, residue in enumerate(self.frames[key]["centroid"]):
                for atom_index in residue:
                    if atom_index != -1:
                        term = self.forces.addParticle(atom_index, [0.0, 0.0, 0.0])
                        self.terms[key]["term"].append(term)
                        self.terms[key]["atom"].append(atom_index)
                        self.terms[key]["residue"].append(residue_index)

        self.length = reference.topology.getNumResidues()
        self.pad = max_len - self.length
        self.scale = scale
        self.device = device
        self.embedding = F.pad(embedding.to(device), (0, 0, 0, self.pad), mode="constant", value=0.0) # (max_len, dim_embed)
        self.mask = torch.tensor([False] * self.length + [True] * self.pad, dtype=torch.bool, device=device, requires_grad=False)  # (max_len,), actual data is False, padding is True
        self.reference = reference
        self.metrics = metrics
    
    def rewards(self, this_metrics:dict[str,float], next_metrics:dict[str,float]):
        rewards = [scale * (next_metrics[metric] - this_metrics[metric]) for metric, scale in self.metrics.items()]
        rewards = torch.tensor(rewards, dtype=torch.float, requires_grad=False)
        return rewards
        
    def interface(self, snapshot:mm.State):
        positions = snapshot.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        velocities = snapshot.getVelocities(asNumpy=True).value_in_unit(unit.angstrom/unit.picosecond)
        positions = torch.tensor(positions, dtype=torch.float, requires_grad=False, device=self.device)
        velocities = torch.tensor(velocities, dtype=torch.float, requires_grad=False, device=self.device)
        if positions.isnan().any() or velocities.isnan().any():
            raise RuntimeError(f"invalid position encountered in simulation")
        else:
            return Interface(self, snapshot, positions, velocities)

class Interface:
    def __init__(self, context:Context, snapshot:mm.State, positions:torch.Tensor, velocities:torch.Tensor): # positions: (N, 3)
        self.context = context
        self.snapshot = snapshot
        self.positions = positions
        self.velocities = velocities

        positions = F.pad(positions, (0, 0, 0, 1), mode='constant', value=0.0)  # (N+1, 3) for empty list indexing
        velocities = F.pad(velocities, (0, 0, 0, 1), mode='constant', value=0.0)  # (N+1, 3)
        self.origins = {key: positions[self.context.frames[key]["centroid"],].mean(dim=1) for key in self.context.frames}  # (L, 3)
        self.drifts = {key: velocities[self.context.frames[key]["centroid"],].mean(dim=1) for key in self.context.frames}  # (L, 3)
        self.attitudes = dict()
        for key, val in self.origins.items():
            centered = positions[self.context.frames[key]["plane"],] - val[:,None,:]
            normal = F.normalize(torch.cross(centered[:,:-1,:], centered[:,1:,:], dim=-1).sum(dim=1), p=2, dim=-1)  # (L, 3)
            axis = (positions[self.context.frames[key]["axis"],] - val[:,None,:]).mean(dim=1)
            axis = F.normalize(axis - normal * (normal * axis).sum(dim=-1, keepdim=True), p=2, dim=-1)  # (L, 3)
            binormal = F.normalize(torch.cross(normal, axis, dim=-1), p=2, dim=-1)  # (L, 3)
            self.attitudes[key] = torch.stack([axis, binormal, normal], dim=-1).transpose(1, 2)  # row major active rotation matrices (L, 3, 3)

        self.heavy = positions[self.context.indices["heavy"],]
    
    def state(self):
        state = torch.cat([
            self.origins["phosphate"],
            self.origins["ribose"],
            self.origins["base"],
            self.drifts["phosphate"],
            self.drifts["ribose"],
            self.drifts["base"],
            logarithm(self.attitudes["phosphate"]),
            logarithm(self.attitudes["ribose"]),
            logarithm(self.attitudes["base"])
        ], dim=-1) # (N, 27)
        state = F.pad(state, (0, 0, 0, self.context.pad), mode='constant', value=0.0)  # (max_len, 27)
        return state
    
    def action(self, action:torch.Tensor):
        action = action.to(self.context.device)[:self.context.length]  # (N, 9)
        action = {
            "phosphate": action[self.context.terms["phosphate"]["residue"],0:3] * self.context.scale / len(FRAMES["phosphate"]["centroid"]),  # (N, 3) evenly distribute force to all atoms in the residue
            "ribose": action[self.context.terms["ribose"]["residue"],3:6] * self.context.scale / len(FRAMES["ribose"]["centroid"]),
            "base": action[self.context.terms["base"]["residue"],6:9] * self.context.scale / len(FRAMES["base"]["centroid"])
        }
        for key in action:
            for term, atom, force in zip(self.context.terms[key]["term"], self.context.terms[key]["atom"], action[key].cpu().tolist()):
                self.context.forces.setParticleParameters(term, atom, force * (unit.kilojoule/(unit.nanometer*unit.mole)))

        return self.context.forces

    def metrics(self):
        metrics = dict()
        with tempfile.TemporaryDirectory() as workspace:
            prediction_path = f"{workspace}/prediction.pdb"
            reference_path = f"{workspace}/reference.pdb"
            app.PDBFile.writeFile(self.context.reference.topology, self.context.reference.positions, file=reference_path)
            app.PDBFile.writeFile(self.context.reference.topology, self.snapshot.getPositions(asNumpy=True), file=prediction_path)
            if ("RMSD" in self.context.metrics) or ("INF" in self.context.metrics) or ("DI" in self.context.metrics) or ("LD" in self.context.metrics):
                metrics["RMSD"] = rmsd(prediction_path, reference_path)
            if "TM-score" in self.context.metrics:
                metrics["TM-score"] = tm_score(prediction_path, reference_path)
            if "lDDT" in self.context.metrics:
                metrics["lDDT"] = lddt(prediction_path, reference_path)
            if "eRMSD" in self.context.metrics:
                metrics["eRMSD"] = ermsd(prediction_path, reference_path)
            if ("INF" in self.context.metrics) or ("DI" in self.context.metrics) or ("LD" in self.context.metrics):
                metrics["INF"], metrics["DI"], metrics["LD"] = inf(prediction_path, reference_path, metrics["RMSD"])
            if "MCQ" in self.context.metrics:
                metrics["MCQ"] = mcq(prediction_path, reference_path, workspace)
        metrics = {name: metrics[name] for name in self.context.metrics}
        return metrics
