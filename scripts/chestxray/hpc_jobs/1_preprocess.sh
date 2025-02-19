#!/bin/bash
#SBATCH --job-name=1_preprocess
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=scripts/chestxray/logs/1_preprocess.out
#SBATCH --error=scripts/chestxray/logs/1_preprocess.err

# Activate the virtual environment
source venv/env_cpu/bin/activate

# Run the federated learning training script
python scripts/chestxray/1_preprocess.py

# Deactivate the virtual environment
deactivate