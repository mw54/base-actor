import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import json

configs = json.load(open(sys.argv[1], "r"))

values = dict()
for model_name, checkpoint_pt in configs["models"].items():
    checkpoint = torch.load(checkpoint_pt, map_location="cpu", weights_only=False)
    values[model_name] = np.array([scale * np.array(checkpoint["history"][key]) for key, scale in zip(configs["keys"], configs["scales"])]).sum(axis=0)
    
values = pd.DataFrame(values)
median_values = values.rolling(window=configs["window_size"], step=configs["window_stride"], min_periods=1).quantile(0.5)
lower_values = values.rolling(window=configs["window_size"], step=configs["window_stride"], min_periods=1).quantile(0.025)
upper_values = values.rolling(window=configs["window_size"], step=configs["window_stride"], min_periods=1).quantile(0.975)
cmap = plt.get_cmap('tab10')
plt.figure(figsize=(3, 3), dpi=300)
for i, model_name in enumerate(configs["models"].keys()):
    plt.plot(median_values[model_name].index, median_values[model_name].values, color=cmap(i), label=model_name)
    plt.fill_between(median_values[model_name].index, lower_values[model_name], upper_values[model_name], color=cmap(i), alpha=0.2)
if len(configs["models"]) > 1:
    plt.legend()
plt.xlabel("Step")
plt.ylabel(configs["display_name"])
plt.xticks(configs["xtick_values"])
plt.yticks(configs["ytick_values"])
plt.subplots_adjust(left=0.22, bottom=0.20, right=0.92, top=0.92)
plt.savefig(configs["output_path"])
