#!/bin/bash
#SBATCH --job-name=6_fedprox_niid
#SBATCH -A MPHIL-DIS-SL2-GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -p ampere
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=scripts/mnist/logs/6_fedprox_niid.out
#SBATCH --error=scripts/mnist/logs/6_fedprox_niid.err
# Activate the virtual environment
source venv/env_gpu/bin/activate

# Run the federated learning training script
python scripts/chestxray/6_fedprox_niid.py

# Deactivate the virtual environment
deactivate