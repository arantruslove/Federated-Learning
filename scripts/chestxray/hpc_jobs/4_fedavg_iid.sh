#!/bin/bash
#SBATCH --job-name=4_fedavg_iid
#SBATCH -A MPHIL-DIS-SL2-GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -p ampere
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=scripts/mnist/logs/4_fedavg_iid.out
#SBATCH --error=scripts/mnist/logs/4_fedavg_iid.err
# Activate the virtual environment
source venv/env_gpu/bin/activate

# Run the federated learning training script
python scripts/chestxray/4_fedavg_iid.py

# Deactivate the virtual environment
deactivate