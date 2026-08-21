# RNADaemon

Reinforcement learning agent for RNA 3D structure prediction. The agent steers molecular dynamics (MD) trajectories toward native-like conformations by applying adaptive, non-conservative external forces within an OpenMM simulation environment.

The system is modeled as a Markov Decision Process:

- **states**: positions, velocities and orientations of RNA functional groups (phosphate, ribose, base)
- **actions**: external forces applied to the centroids of the functional groups
- **rewards**: derived from geometric similarity metrics (RMSD, eRMSD, lDDT, TM-score, INF, MCQ) against a reference structure. 
- **policy**: trained with a SAC/REDQ/DROQ variant using a Transformer actor-critic architecture.

## Repository Structure

```
RNADaemon/
├── data/                        # Data pipeline
│   ├── initialize.py            # Create SQLite database schema
│   ├── append.py                # Parse CIF files, fix structures, minimize, and populate database
│   ├── embed.py                 # Compute one-hot and ERNIE-RNA embeddings
│   ├── sample.py                # Generate SimRNA decoys and relax with OpenMM
│   ├── train/                   # Training set configs, download script and database
│   └── test/                    # Test set configs, download script and database
│
├── models/                      # Model definitions and training loop
│   ├── modules.py               # Transformer building blocks, policy/value heads
│   ├── agent.py                 # Actor and Critics (ensemble) modules
│   ├── formatter.py             # State/action/reward interface between OpenMM and PyTorch
│   ├── simulation.py            # Per-worker simulation process
│   ├── environment.py           # Multi-process worker pool and actor inference
│   ├── algorithm.py             # SAC trainer, replay buffer, training loop
│   ├── main.py                  # Entry point: launches environment and algorithm processes
│   ├── export.py                # Export actor weights from a checkpoint
│   └── demo.py                  # Run a single guided simulation with a trained actor
│
└── results/                     # Evaluation and analysis
    ├── datasets/                # Data demographics 
    │   ├── composition.py       # Sequence nucleotide compositions
    │   ├── length.py            # Sequence length distribution
    │   ├── interactions.py      # Nucleotide proportion per sequence participating in base interactions
    │   ├── structures.py        # Nucleotide proportion per sequence participating in structure motifs
    │   └── leakage.py           # Sequence and structure similarity between datasets
    ├── training/                # Training-time metrics
    │   └── history.py           # Plot training metrics versus training steps
    ├── trajectory/              # Collect full trajectories on the test set
    │   ├── trajectory.py        # Multi-process trajectory collection
    │   ├── append.py            # Add best-scoring frame per trajectory to test database
    │   └── export.py            # Export collected trajectory and topology
    ├── external/                # Baseline predictions (AlphaFold3, FARFAR2, RhoFold, etc.)
    │   ├── sample.py            # Run SimRNA baseline
    │   ├── simulate.py          # Run unbiased MD baseline
    │   └── append.py            # Fix and append external predictions into test database
    ├── benchmark/               # Score predictions with RNAdvisor
    │   ├── benchmark.py         # Parallel evaluation against external tools
    │   ├── models.py            # Strip-/box-plot comparison across models
    │   ├── steps.py             # Score vs. training step plot
    │   └── significance.py      # Friedman + Nemenyi post-hoc significance tests
    ├── landscape/               # Energy/value landscape visualisation via tICA
    │   └── landscape.py
    └── correlations/            
        └── correlations.py      # Q-value vs. metric correlation plots
```

## Installation

The project depends on several packages that require manual installation in addition to those available via pip.

### Python dependencies

```bash
pip install torch openmm pdbfixer biopython tqdm numpy matplotlib seaborn pandas scipy scikit-posthocs rnadvisor
```

### External packages

| Package        | Purpose                               |
|----------------|---------------------------------------|
| SimRNA         | Coarse-grained RNA structure sampling |
| ERNIE-RNA      | Pre-trained RNA sequence embeddings   |
| barnaba        | RMSD / eRMSD calculation              |
| OpenStructure  | lDDT scoring                          |
| USalign        | TM-score calculation                  |
| RNA_normalizer | INF calculation                       |
| mcq4structures | MCQ torsion-angle metric              |

## Usage

### Build the database

```bash
# Initialise schema
python data/initialize.py data/train/train.db

# Download CIF files
python data/train/download.py

# Parse, fix and minimise structures
python data/append.py data/train/train.db "data/train/cif/*.cif"

# Generate SimRNA decoys (initial conformations and diverse samples)
python data/sample.py data/train/configs/initial.json
python data/sample.py data/train/configs/cluster.json

# Compute embeddings
python data/embed.py data/train/configs/embed.json
```

Repeat the same steps with `data/test/` paths to build the test database.

### Train

```bash
export LOG_LEVEL=INFO
export LOG_FILE=models/*/<logfile>.log
python models/main.py models/*/<config>.json
```

Each JSON config controls the actor/critic architecture, SAC hyper-parameters, replay buffer capacity, simulation settings, and source-table sampling weights.

### Evaluate

```bash
# Collect trajectories on the test set
export LOG_LEVEL=INFO LOG_FILE=results/trajectory/*/<logfile>.log
python results/trajectory/trajectory.py results/trajectory/*/<config>.json

# Extract best frame per trajectory
python results/trajectory/append.py <trajectories>.pt data/test/test.db <trajectories>

# Score against baselines
python results/benchmark/benchmark.py results/benchmark/*/models.json
python results/benchmark/models.py results/benchmark/*/models.csv <metric> 1 results/benchmark/*/models.pdf
python results/benchmark/significance.py results/benchmark/*/models.csv results/benchmark/*/significance.csv
```

### Export actor weights

```bash
python models/export.py models/*/<config>.json models/*/<checkpoint>.pt models/demo/<actor>.pt
```

### Demo

```bash
python models/demo.py models/demo/demo.json models/demo/<actor>.pt
```

Runs a single guided simulation and writes trajectory reporters (`.csv`, `.dcd`) to the path specified in the config.

## Configuration

All training and evaluation runs are controlled by JSON files. Key fields shared across configs:

| Field                   | Description                                                               |
|-------------------------|---------------------------------------------------------------------------|
| `{actor,critic}_params` | Transformer depth, width, head count                                      |
| `simulation_params`     | MD temperature, friction, timestep, horizon length                        |
| `formatter_params`      | Active metrics and their reward signs, reward scale                       |
| `environment_params`    | Database path, source-table sampling weights                              |
| `trainer_params`        | SAC α, γ, τ, gradient clipping expectile, learning rates, checkpoint path |
| `buffer_params`         | Replay buffer capacity and reward combination weights                     |
