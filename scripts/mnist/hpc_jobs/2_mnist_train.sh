#!/bin/bash
#SBATCH --job-name=2_mnist_train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=scripts/mnist/logs/2_mnist_train.out
#SBATCH --error=scripts/mnist/logs/2_mnist_train.err

# Activate the virtual environment
source env_site/bin/activate

# Run the federated learning training script
python scripts/mnist/2_mnist_train.py

# Deactivate the virtual environment
deactivate