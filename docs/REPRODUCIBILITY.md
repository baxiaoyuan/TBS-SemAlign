# 运行与复现

两个项目都使用 Python 包名 tbsv6，请分别建环境，不要在同一环境中同时以 editable 模式安装。原始数据必须按各项目配置重新准备；服务器上 DEC/data 原本链接到 TBSV6/data，Git 中不会复制这个绝对路径链接。

```bash
cd projects/TBSV6_DEC
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

GPU/CUDA/PyTorch 版本需按实际硬件选择，环境文件是历史配置而非跨机器锁定保证。先阅读 configs/train.yaml、docs/DATASET_PROTOCOL.md 和对应实验协议。

主要入口可在 scripts/ 中按 train、evaluate、run_equal_supervision、mil_tbs、source_heldout、doctor、ai_report_audit 检索。原执行参数可能包含服务器绝对路径，迁移时需改为新环境路径；本归档不擅自改写历史训练配置来声称已复现。

模型权重下载后按 weights/checkpoints.json 的 project/path 恢复到各项目相对目录，并校验 SHA-256。人工复核使用 physician_review 的结构化初次和补充标签；自由文本和原图不在仓库。医生监督训练须使用明确训练 split，不能将审计标签重新混入待评价模型。

如需启动复核 Web，请配置新的账号秘密，不使用源码中的历史默认凭据；研究归档不会启动服务或开放端口。
