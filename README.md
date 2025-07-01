# Federated Learning and Class Imbalances

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

## Description

Federated Learning With Class Imbalances aims to compare the training of federated learning algorithms on non-IID data settings. In particular, it compares the performance of FedProx to that of FedAvg to determine if FedProx is capable of improving performance under class imbalances.

Federated learning simulations are first performed on the MNIST dataset, following the works of https://proceedings.mlr.press/v54/mcmahan17a?ref=https://githubhelp.com and https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html. Federated learning is then performed on the ChestX-ray14 dataset which does not directly reproduce the works of any other publications.

`fl_core/` is an installable package that contains core federated learning modules.

`report/` contains the project report and executive summary.

`scripts/` contains scripts used to preprocess the ChestX-ray14 dataset, fetch the MNIST dataset, and reproduce the experiments in the report.

`results/` includes CSVs that contain results from the experiments. The notebooks are used to present the results contained in the CSVs.

## Table of Contents

- [Data Availability](#data-availability)
- [Installation](#installation)
- [Usage](#usage)
- [Features](#features)
- [License](#license)
- [Autogeneration Tools](#autogeneration-tools-declaration)

## Data Availability

- The MNIST dataset does not need a manual download. Fetching the data is covered in the [Usage](#usage) section.
- The ChestX-ray14 dataset requires manual download from https://nihcc.app.box.com/v/ChestXray-NIHCC/folder/37178474737. The tar files contained in the folder must also be extracted.

## Installation

Once the repository is cloned, the environment can either be set up through a virtual environment, or Docker:

#### Virtual Environment

1. Create a virtual environment:

```
python -m venv env_site
```

2. Activate the virtual environment:

   On Linux/Mac: `source env_site/bin/activate`
   On Windows: `env_site/scripts/activate`

3. Install the requirements:

```
pip install requirements.txt
```

#### Docker

1. Build the Docker image:

```
docker build -t fl .
```

2. Start a container from the image:

```
docker run -p 8888:8888 -v ${PWD}:/fl fl
```

3. Start a bash shell in the container:

```
docker exec -it <container_id> bash
```

## Usage

This section outlines how to run the containers after installation.

- To fetch the MNIST data:

```
python scripts/mnist_fetch_data.py
```

- To preprocess the ChestX-ray14 dataset, first make sure the raw images are contained in `data/chestxray_images` and tar files are extracted, then run:

```
python chestxray_preprocess.py
```

#### MNIST Experiments

To reproduce an MNIST experiment, run the following command:

```
python scripts/run_mnist.py <experiment_type> --seed=<int>
```

`<experiment_type>` should be one of `fedavg_mlp`, `fedavg_cnn`, `fedbench_iid`, `fedbench_fedavg`, or `fedbench_fedprox`.

`--seed` is used to set the random seed, which to reproduce the results seen in the paper, is 1, 2 and 3.

`--wandb` is an optional additional flag to activate Weights and Biases logging.

#### ChestX-ray14 Experiments

To reproduce a ChestX-ray14 experiment, run the following command:

```
python scripts/run_chestxray.py <experiment_type> --seed=<int>
```

`<experiment_type>` should be one of `strd_train`, `iid_fedavg`, `niid_fedavg`, or `niid_fedprox`.

`--seed` is used to set the random seed, which to reproduce the results seen in the paper, is 1, 2 and 3.

`--wandb` is an optional additional flag to activate Weights and Biases logging.

## License

This project is licensed under the [MIT License](https://opensource.org/license/mit/).

## Autogeneration Tools Declaration

Generative AI was used to assist in the development of this project in the following ways:

1. Generation of all Google-style docstrings.
2. Writing the `plot_scenarios` function in `fl_core/plot.py`.
3. Writing the `set_seed` function in `fl_core/utils.py`.
4. Refactoring `run_mnist.py` for readability which was then used as a template to create `run_chestxray.py`.
