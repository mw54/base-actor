import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from tqdm import tqdm
import torch
import sys

landscapes_pt = sys.argv[1]
contour_levels = int(sys.argv[2])
color_label = sys.argv[3]
output_prefix = sys.argv[4]

def plot(axes:torch.Tensor, landscape:torch.Tensor, trajectory:torch.Tensor, initialization:torch.Tensor, reference:torch.Tensor, levels:str, label:str, title:str, path:str):
    plt.figure(figsize=(4, 3), dpi=300)
    ct = plt.contourf(*[axis.cpu() for axis in axes], landscape.cpu(), levels=levels, cmap="viridis")
    plt.plot(trajectory[:,0].cpu(), trajectory[:,1].cpu(), color="white", path_effects=[pe.Stroke(linewidth=2, foreground='dimgrey'), pe.Normal()], label="Trajectory")
    plt.scatter(initialization[:,0].cpu(), initialization[:,1].cpu(), color="white", edgecolors="dimgrey", linewidth=0.3, marker="^", zorder=3, label="Initialization")
    plt.scatter(reference[:,0].cpu(), reference[:,1].cpu(), color="white", edgecolors="dimgrey", linewidth=0.3, marker="s", zorder=3, label="Reference")
    plt.colorbar(ct, label=label, pad=0.02, shrink=0.8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

landscapes = torch.load(landscapes_pt, map_location="cpu", weights_only=False)
for landscape in tqdm(landscapes, desc="Visualize"):
    identifier = landscape["identifier"]
    plot(landscape["axes"], landscape["landscape"], landscape["trajectory"], landscape["initialization"], landscape["reference"], levels=contour_levels, label=color_label, title=identifier, path=f"{output_prefix}{identifier}.pdf")
