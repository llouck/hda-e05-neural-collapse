# E05 · 神经网络学会分类后，同类图片会聚在一起吗？

高维数据课程大作业。用手写数字分类实验，比较训练样本 A 和评估样本 B 的隐藏层表示。重点观察准确率趋稳后，类内散度、类间散度和两者的比值是否还在变化。

## 今天从哪里开始

两人先各自写一句预测和理由，讨论后定稿。**写完再运行**，保留最初的判断。打开 [第 7 天记录](work/day07.md) 填写。

| 负责人 | 第一项工作 | 交给对方的材料 |
| --- | --- | --- |
| llouck | 在 [Notebook](experiment/lab.ipynb) 填写 `prediction` 和 `why`，保持 `extra = None`，运行至第 3 节 | 训练 1 轮、种子 17 的 A/B 散度比和保存输出的 Notebook |
| raven07136 | 读 [任务书](docs/task.pdf) 与 [原论文](https://doi.org/10.1073/pnas.2015509117)，定位 NC1–NC4。收到结果后独立复核 | [证据表](report/evidence.csv) 首行、[文献定位](work/reading.md) 和首对结果的核验记录 |

先由 llouck 提交实验文件和首轮记录，raven07136 更新本地后再填写复核栏。文献记录可同步进行。两人各自在本地运行，统一由 llouck 合并 Notebook 输出，raven07136 维护论文主稿。

## 启动实验

在仓库根目录打开终端，使用自己的 Python 环境运行以下命令。

```bash
cd experiment
python -m pip install -r requirements.txt
python -m jupyterlab
```

打开 `lab.ipynb`。同目录的 `data.npz` 已包含完整教学样本，`preview.csv` 仅供预览。第 3 节显示首对结果，第 7 节导出文件到 `experiment/output/`。重跑会覆盖输出，先提交需保留的版本。

## 三次检查

| 节点 | 提交内容 |
| --- | --- |
| [第 7 天](work/day07.md) | 题号、预测、理由、第一对结果 |
| [第 14 天](work/plan.md#第-14-天) | 加一档训练轮数，交一张图、证据表草稿和一个未解释的问题 |
| [第 21 天](work/plan.md#第-21-天) | 提交按题号和学号命名的 ZIP，准备 90 秒说明 |

具体日期以教师公告为准。详见 [正式任务书](docs/task.pdf)、[双人工作清单](work/plan.md) 和 [论文模板](report/paper.qmd)。

## 数据来源

Alpaydin 与 Kaynak，[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)，UCI，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。课程包通过 scikit-learn 的 load_digits 读取 1797 张图像，按类别分层抽取 600 张（种子 17），保存为 NPZ。教学划分未按书写者分组。
