#!/usr/bin/env bash
#SBATCH -A MST114566
#SBATCH -J SDAR_train
#SBATCH -p 16gpus
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=48:00:00
#SBATCH -o logs/train_%j.out
#SBATCH -e logs/train_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

source .venv-sdar/bin/activate
python script/train_launcher.py "$@"
