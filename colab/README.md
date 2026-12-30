# CIFAR-100-C · ResNet-34 · Domain-wise

[在 Colab 打开笔记本](https://colab.research.google.com/github/jinpeng0857/FedRAS/blob/master/colab/CIFAR34_Domain_STD.ipynb)

1. 选择 GPU，填写第一格的 MODEL 和 CIFAR_C。MODEL 指向已解压、可信且完整的 FedACG ResNet-34 权重文件，需包含 lookahead_anchor。CIFAR_C 指向包含 labels.npy 的 CIFAR-100-C 目录或数据压缩包。
2. OUT 指向 Drive 中的专用结果目录。STATS 可选，只能使用同一权重生成的统计文件。留空会自动下载干净 CIFAR-100 并生成一次统计文件。CODE_ZIP 留空会从本仓库 master 获取脚本，也可填写配套代码 ZIP 的 Drive 路径。
3. 全部运行。中断后使用相同输入和 OUT 重跑，已完成的单方法单种子结果会保留，未完成的一轮从头开始。更换权重、数据或代码版本时请使用新 OUT。

Tent、EATA、SAR、ASR、ReCAP、FedRAS 采用项目统一评测协议。仅测试 Domain-wise，每个域重置模型与适应状态。每轮覆盖 15 个域，每域 severity 5、10,000 张图，batch size 128。测试 seed 0 使用原顺序，1 和 2 分别打乱域内顺序，各方法共享相同顺序。无训练、Continual 或回访评测。

完成后 OUT 下有 18 个结果 JSON、protocol.json 和 summary.csv。每种方法有 15 行域准确率和一行 Avg。Avg 先对每轮的 15 域取均值，再对三轮计算均值与样本标准差（ddof=1）。准确率以百分数表示，标准差以百分点表示，反映单一训练权重的测试波动。
