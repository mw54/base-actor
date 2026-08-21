import torch
import sys
import matplotlib.pyplot as plt

trajectories_pt = sys.argv[1]
metric_index = int(sys.argv[2])
metric_name = sys.argv[3]
output_path = sys.argv[4]

trajectories = torch.load(trajectories_pt, map_location="cpu", weights_only=False)
xs = list()
qs = list()

for trajectory in trajectories:
    xs.extend(trajectory["metrics"][1:,metric_index].tolist())
    qs.append(trajectory["values"].mean(dim=1))

plt.figure(figsize=(3, 3), dpi=300)
plt.scatter(xs, qs, marker=".", s=2)
plt.xlabel(metric_name)
plt.ylabel("Mean Q-Value")
plt.subplots_adjust(left=0.23, bottom=0.2, right=0.93, top=0.9)
plt.savefig(output_path)
plt.close()
