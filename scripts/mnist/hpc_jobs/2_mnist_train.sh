#!/bin/bash
#SBATCH --job-name=2_mnist_train
#SBATCH -A MPHIL-DIS-SL2-GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -p ampere
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=scripts/mnist/logs/2_mnist_train.out
#SBATCH --error=scripts/mnist/logs/2_mnist_train.err

# Activate the virtual environment
source venv/env_gpu/bin/activate

# Run the federated learning training script
python scripts/mnist/2_mnist_train.py

# Deactivate the virtual environment
deactivate