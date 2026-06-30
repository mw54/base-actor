from rdkit import Chem
from rdkit.Chem import rdDepictor, rdMolTransforms, Draw
import numpy as np
import sys

core = "[*][C@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@@H]1O"
nucleotides = {
    "AMP": "C1=NC2=C(N1[C@H]3[C@@H]([C@@H]([C@H](O3)COP(=O)(O)O)O)O)N=C(NC2=N)N",
    "UMP": "O=C1NC(=O)C=CN1[C@H]2[C@@H]([C@@H]([C@H](O2)COP(=O)(O)O)O)O",
    "GMP": "C1=NC2=C(N1[C@H]3[C@@H]([C@@H]([C@H](O3)COP(=O)(O)O)O)O)N=C(NC2=O)N",
    "CMP": "NC1=NC(=O)N(C=C1)[C@H]2[C@@H]([C@@H]([C@H](O2)COP(=O)(O)O)O)O"
}

input_key = sys.argv[1]
output_file = sys.argv[2]

theta = np.pi * 5/6
rotation = np.array([
    [np.cos(theta), -np.sin(theta), 0.0, 0.0],
    [np.sin(theta),  np.cos(theta), 0.0, 0.0],
    [0.0,           0.0,           1.0, 0.0],
    [0.0,           0.0,           0.0, 1.0]
])

core = Chem.MolFromSmarts(core)
rdDepictor.Compute2DCoords(core)
rdMolTransforms.TransformConformer(core.GetConformer(), rotation)
mol = Chem.MolFromSmiles(nucleotides[input_key])
rdDepictor.Compute2DCoords(mol)
rdDepictor.GenerateDepictionMatching2DStructure(mol, core)

drawer = Draw.rdMolDraw2D.MolDraw2DSVG(400, 300)
drawer.DrawMolecule(mol)
drawer.FinishDrawing()

with open(output_file, "w") as f:
    f.write(drawer.GetDrawingText())
