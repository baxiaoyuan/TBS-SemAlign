#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-tbsv6}"
PROJECT_ROOT="${2:-/hy-tmp/TBS/TBSV6}"
CONDA_MAIN="https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main"
CONDA_FORGE="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge"
PYPI_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
PYTORCH_MIRROR="https://mirrors.aliyun.com/pytorch-wheels/cu124"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n "${ENV_NAME}" --override-channels \
  -c "${CONDA_MAIN}" -c "${CONDA_FORGE}" python=3.11 pip=24
conda activate "${ENV_NAME}"

python -m pip config set global.index-url "${PYPI_MIRROR}"
python -m pip config set global.timeout 120
python -m pip install --upgrade pip setuptools wheel
python -m pip install 'torch==2.5.1+cu124' 'torchvision==0.20.1+cu124' \
  --index-url "${PYTORCH_MIRROR}" --extra-index-url "${PYPI_MIRROR}"
python -m pip install -r "${PROJECT_ROOT}/requirements-dev.txt"
python -m pip install -e "${PROJECT_ROOT}"

conda install -y --override-channels -c "${CONDA_FORGE}" aria2 openslide
export HF_ENDPOINT=https://hf-mirror.com
python "${PROJECT_ROOT}/scripts/check_environment.py"
