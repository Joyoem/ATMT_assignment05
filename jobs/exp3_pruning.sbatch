#!/bin/bash
#SBATCH --job-name=atmt-a5-pruning
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/exp3-%j.out

set -euo pipefail

cd "$HOME/projects/atmt_a5"
source ../atmt_a3/.venv/bin/activate

python -u scripts/experiment3_pruning.py
