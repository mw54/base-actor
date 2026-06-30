import torch
import sys
import matplotlib.pyplot as plt

trajectories_pt = sys.argv[1]
field_name = sys.argv[2]
metric_index = int(sys.argv[3])
metric_name = sys.argv[4]
output_path = sys.argv[5]

trajectories = torch.load(trajectories_pt, map_location="cpu", weights_only=False)
xs = list()
qs = list()

for serial, trajectory in trajectories.items():
    xs.extend(trajectory[field_name][1:,metric_index].tolist())
    qs.append(trajectory["values"].mean(dim=1))

plt.figure(figsize=(3, 3), dpi=300)
plt.scatter(xs, qs, marker=".", s=2)
plt.xlabel(metric_name)
plt.ylabel("Mean Q-Value")
plt.tight_layout()
plt.savefig(output_path)
plt.close()
