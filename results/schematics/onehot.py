import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch
import sys

length = int(sys.argv[1])
features = int(sys.argv[2])
cmap = sys.argv[3]
output_path = sys.argv[4]
indices = torch.randint(0, features, (length,))
matrix = F.one_hot(indices, features)

plt.figure(figsize=(features * 0.1, length * 0.1), dpi=300)
plt.imshow(matrix, cmap, aspect='equal')
plt.axis('off')
plt.savefig(output_path)
