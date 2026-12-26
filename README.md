LapImpute: Graph Node Feature Imputation
========================================

This repository contains the code for LapImpute, a graph-based node
feature imputation method built on top of GNNs and k-NN style
initialization. The implementation focuses on imputing missing node
features on citation, web, and heterophilous graphs under various
missing-rate settings.

Directory layout
----------------

Key files and folders:

- `lapimpute.py`: main training / imputation script for LapImpute.
- `lapimpute.sh`: shell script to run LapImpute across multiple datasets.
- `util_funcs.py`: utility functions for dataset loading, k-NN
  imputation, similarity computation, evaluation metrics, and plotting.
- `data/`: root directory for graph datasets, including the Cornell raw files.
- `logs/`: log files from LapImpute runs.

Environment
-----------

The code was developed and tested with the following library versions:

- Python: **3.9.22**
- PyTorch (`torch`): **2.0.1+cu117**
- PyTorch Geometric (`torch_geometric`): **2.6.1**

Other Python dependencies:

- `numpy`
- `scipy`
- `scikit-learn`
- `matplotlib`
- `hnswlib`
- `torch-cluster` for k-NN graph construction
- `torch-sparse` and `torch-scatter`

Example conda setup (adapt the environment name, versions, and CUDA build
to your system):

```bash
conda create -n lapimpute python=3.9
conda activate lapimpute

# Install PyTorch for CUDA 11.7
pip install torch==2.0.1+cu117 --index-url https://download.pytorch.org/whl/cu117

# Install PyG and extensions built for PyTorch 2.0 and CUDA 11.7
pip install torch-geometric==2.6.1
pip install --only-binary=:all: torch-cluster torch-sparse torch-scatter -f https://data.pyg.org/whl/torch-2.0.0+cu117.html

# Other dependencies
pip install numpy scipy scikit-learn matplotlib hnswlib
```

Data
----

LapImpute expects datasets to live under the local `data/` directory
in the usual PyTorch Geometric layout. Examples include:

- Planetoid-style citation networks (e.g., Cora, Citeseer, Pubmed)
- WebKB and related Web graphs (e.g., Cornell, Texas, Wisconsin)
- Amazon / Coauthor graphs
- HeterophilousGraphDataset benchmarks under `data/hetero`

Most datasets are downloaded automatically by `torch_geometric` the
first time they are requested, using the root paths in `util_funcs.py`
(`./data` and `./data/hetero`).
The Cornell raw files are included, and PyTorch Geometric processes them
on first use.

Running LapImpute
-----------------

This release provides a runnable LapImpute example under entry-wise
missing completely at random (MCAR). The masked entries are divided
between validation and test with equal probability.

From this directory, after activating your Python environment:

```bash
bash lapimpute.sh
```

The script `lapimpute.sh` iterates over a predefined list of datasets and
calls `lapimpute.py` with default hyperparameters (missing rate, group size,
training epochs, etc.). To run a single dataset or override arguments directly,
call the Python entrypoint:

```bash
python -u lapimpute.py --dataset Cora --mr 0.6 --group_size 10
```

During training, logs are written into `logs/`, and intermediate
artifacts such as filled features and sparse adjacency matrices are
stored in `features/`. The logs show validation metrics by epoch and
include test metrics in the final summary for the validation-selected epochs.

Reproducibility tips
--------------------

- Keep a copy of the exact `conda list` or `pip freeze` from your
  environment for future reference.
- When changing GPU drivers or CUDA versions, ensure PyTorch and PyG are
  reinstalled with matching CUDA builds.
- Use the same dataset versions and splits as produced by
  `torch_geometric` to avoid subtle distribution differences.
