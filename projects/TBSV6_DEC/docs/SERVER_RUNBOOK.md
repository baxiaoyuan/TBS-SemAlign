# TBSV6 新服务器运行手册

## 1. 从本机上传工程

在本机终端执行：

```bash
rsync -avh --progress \
  -e 'ssh -p 50605' \
  /Users/wendy/Downloads/TBS/TBSV6/ \
  root@i-2.gpushare.com:/hy-tmp/TBS/TBSV6/
```

随后登录：

```bash
ssh -p 50605 root@i-2.gpushare.com
cd /hy-tmp/TBS/TBSV6
```

## 2. 创建 Conda 环境并安装依赖

推荐一键执行：

```bash
cd /hy-tmp/TBS/TBSV6
bash scripts/bootstrap_china_mirrors.sh tbsv6 /hy-tmp/TBS/TBSV6
conda activate tbsv6
```

对应的完整手动指令：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n tbsv6 --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.11 pip=24
conda activate tbsv6

python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip config set global.timeout 120
python -m pip install --upgrade pip setuptools wheel

python -m pip install 'torch==2.5.1+cu124' 'torchvision==0.20.1+cu124' \
  --index-url https://mirrors.aliyun.com/pytorch-wheels/cu124 \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple

cd /hy-tmp/TBS/TBSV6
python -m pip install -r requirements-dev.txt
python -m pip install -e .
conda install -y --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  aria2 openslide

export HF_ENDPOINT=https://hf-mirror.com
python scripts/check_environment.py
```

`torch` 使用阿里云 CUDA 12.4 轮子镜像，其他 Python 依赖使用清华 PyPI 镜像，Conda 包使用清华镜像。A800 支持 BF16，训练配置已经启用 BF16。

## 3. 将两位医生复核数据迁移到新服务器

在新服务器执行以下命令，命令会提示输入旧服务器密码：

```bash
cd /hy-tmp/TBS/TBSV6
mkdir -p data/doctor_reviews/raw

scp -P 14082 -r \
  root@connect.westb.seetacloud.com:/root/autodl-tmp/TBS/pathologist_review_reports/annotations/reviewers \
  /hy-tmp/TBS/TBSV6/data/doctor_reviews/raw/

scp -P 14082 -r \
  root@connect.westb.seetacloud.com:/root/autodl-tmp/TBS/pathologist_review_reports/published \
  /hy-tmp/TBS/TBSV6/data/doctor_reviews/raw/
```

核对数据并建立两医生共识：

```bash
find data/doctor_reviews/raw/reviewers/doctor1/cases -type f -name '*.json' | wc -l
find data/doctor_reviews/raw/reviewers/doctor2/cases -type f -name '*.json' | wc -l
python scripts/import_doctor_reviews.py
cat data/processed/doctor_reviews/summary.json
```

共识策略拆分为三个目标：两位医生共同确认“清晰/可接受且为上皮细胞”形成技术质量正例；是否支持目标诊断形成独立的诊断支持标签；失焦、伪影、非上皮、炎症、化生、黏液等形成分类型混淆项标签。三个目标分别训练，避免把清晰的阴性细胞和不支持某个阳性诊断混成低质量图像。隐藏的 `.ipynb_checkpoints` 自动排除。

## 4. 下载公开数据

### 4.1 自动下载 CCCID V2、RIVA、LBC、APCData 与 SIPaKMeD

```bash
cd /hy-tmp/TBS/TBSV6
conda activate tbsv6

python scripts/download_datasets.py \
  --datasets cccid_v2 riva lbc apcdata sipakmed \
  --connections 8

python scripts/extract_archives.py --datasets cccid_v2 riva lbc apcdata sipakmed
```

下载程序通过 Zenodo、Mendeley Data 公共 ZIP 端点和数据作者发布的 Kaggle 条目获取原始文件。Zenodo 文件执行官方散列校验，`aria2c` 使用多连接续传。

### 4.2 Mendeley LBC 与 APCData 手动备选流程

先在浏览器接受数据许可并下载：

- <https://data.mendeley.com/datasets/zddtpgzv63/4>
- <https://data.mendeley.com/datasets/ytd568rh3p/1>

把压缩包从本机上传：

```bash
scp -P 50605 /本机路径/LBC压缩包.zip \
  root@i-2.gpushare.com:/hy-tmp/TBS/TBSV6/data/incoming/

scp -P 50605 /本机路径/APCData压缩包.zip \
  root@i-2.gpushare.com:/hy-tmp/TBS/TBSV6/data/incoming/
```

在服务器登记和解压：

```bash
cd /hy-tmp/TBS/TBSV6
mkdir -p data/incoming

python scripts/register_manual_dataset.py \
  --dataset lbc \
  --archive data/incoming/LBC压缩包.zip

python scripts/register_manual_dataset.py \
  --dataset apcdata \
  --archive data/incoming/APCData压缩包.zip

python scripts/extract_archives.py --datasets lbc apcdata
```

### 4.3 BMT

在 Synapse 页面接受许可并下载：<https://www.synapse.org/Synapse:syn55259257>

上传后执行：

```bash
python scripts/register_manual_dataset.py --dataset bmt --archive data/incoming/BMT.zip
python scripts/extract_archives.py --datasets bmt
```

### 4.4 SIPaKMeD

本机已有 SIPaKMeD 时可直接传输：

```bash
rsync -avh --progress -e 'ssh -p 50605' \
  /Users/wendy/Downloads/TBS/data/raw/sipakmed/ \
  root@i-2.gpushare.com:/hy-tmp/TBS/TBSV6/data/raw/sipakmed/extracted/
```

## 5. 预检查

```bash
cd /hy-tmp/TBS/TBSV6
conda activate tbsv6
export HF_ENDPOINT=https://hf-mirror.com

python -m compileall -q tbsv6 scripts
pytest -q
python scripts/check_environment.py
```

## 6. tmux 串行训练主模型

```bash
cd /hy-tmp/TBS/TBSV6
conda activate tbsv6
mkdir -p logs
PYTHON_BIN="$(which python)"

tmux kill-session -t tbsv6_main 2>/dev/null || true
tmux new-session -d -s tbsv6_main \
  "cd /hy-tmp/TBS/TBSV6 && \
   export HF_ENDPOINT=https://hf-mirror.com && \
   export PYTHONUNBUFFERED=1 && \
   exec '$PYTHON_BIN' scripts/run_pipeline.py \
     --datasets cccid_v2 riva apcdata lbc bmt sipakmed \
     > logs/tbsv6_main_console.log 2>&1"

tmux ls
tail -f /hy-tmp/TBS/TBSV6/logs/tbsv6_main_console.log
```

重新连接训练窗口：

```bash
tmux attach -t tbsv6_main
```

按 `Ctrl-b` 后按 `d` 可退出窗口并保持训练。

## 7. 从指定阶段继续

训练阶段名称：

```text
doctor_consensus
manifest
quality_gate
split
report_capacity
locator
segmenter
materialize_rois
semproto
evaluation
report_gate_calibration
report_pool
```

示例：从 ROI 物化继续。

```bash
python scripts/run_pipeline.py \
  --start-at materialize_rois \
  --datasets cccid_v2 riva apcdata lbc bmt sipakmed
```

## 8. 结果位置

```text
/hy-tmp/TBS/TBSV6/results/main/metrics.json
/hy-tmp/TBS/TBSV6/results/main/locator/best.pt
/hy-tmp/TBS/TBSV6/results/main/segmenter/best.pt
/hy-tmp/TBS/TBSV6/results/main/semproto/best.pt
/hy-tmp/TBS/TBSV6/results/main/report_gate_calibration.json
/hy-tmp/TBS/TBSV6/data/processed/manifests/report_capacity.json
/hy-tmp/TBS/TBSV6/results/reports/strict_4x50/
```

报告发布成功时，`strict_4x50/manifest.json` 记录200份报告，四类各50份。配额检查结果位于 `strict_4x50/release_gate.json`。
