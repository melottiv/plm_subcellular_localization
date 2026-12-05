#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ai4bio2026
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00 
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --partition=all_usr_prod
#SBATCH --output=logs/extr_%j.out
#SBATCH --error=logs/extr_%j.err

# check gpu stats 
nvidia-smi

# load your environment
# NOTE: venv is preferred to conda
source path_to_your_env

# export these variables to use the shared cache
export HF_HUB_CACHE=/work/h2020deciderficarra_shared/cache_plm
export HF_HUB_OFFLINE=1

# run your script
# NOTE: -u prints on log files throughout execution
python -u test.py