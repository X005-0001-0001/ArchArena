# ArchArena

**一个背不了、刷不动、但最后仍然给你一个数字的榜单。**

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.XXXXXXX"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg" alt="DOI"></a>
  <a href="https://github.com/X005-0001-0001/ArchArena"><img src="https://img.shields.io/badge/GitHub-ArchArena-181717?logo=github" alt="GitHub"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch" alt="PyTorch"></a>
  <a href="https://orcid.org/0009-0006-4332-1295"><img src="https://img.shields.io/badge/ORCID-0009--0006--4332--1295-green" alt="ORCID"></a>
</p>

[English](README.md) · **中文文档**

> 大多数大模型榜单量的是模型**已经吸收**了多少东西。
> ArchArena 量的是模型能不能**发明**——而且最后仍然给出一个可复现的数字。

---

## 别的榜单坏在哪

现在的 AI 基准有两类，**两类都是结构性坏掉的，不是修修补补能好的**。

**第一类可以背。** MMLU、GSM8K、HumanEval、AIME、C-Eval——题目是固定文本。
题目会漏进预训练语料。一个见过测试集的模型，**即使根本不会做这个任务也能拿高分**。
整个领域已经悄悄接受了这件事：污染研究照发，"留出集"用一年就退役，然后大家
继续引用那些数字。**因为答案存在于一个有限空间里，而这个空间是公开的。**

**第二类主观或片面。** 鹈鹕测试——让模型画一只骑自行车的鹈鹕——很好玩，也确实
能反映视觉品味，但**审美是主观判断，而判断不可复现**。另一类客观但片面：数
"strawberry" 里有几个 r、解这一个谜题、遵循这一种格式。你只知道了模型会做一件事。

这两类都没量到五年尺度上真正重要的东西：**这个系统会不会做研究？**

ArchArena 问的是另一个问题。

---

## 题目：设计一个神经网络

给你一个冻结的 GPT 外壳。全部固定：分词器、词嵌入、输出头、优化器、调度、
数据、batch、参数预算。你唯一能动的是**主体（body）**——嵌入和输出头之间那一层。

```python
h = wte(x) + wpe(pos)        # 冻结：词嵌入 + 位置嵌入
h = body(h)                  # ← 你写这里
logits = head(h)             # 冻结：输出头
```

```python
class Body(nn.Module):
    def forward(self, h: Tensor[B, 256, 128]) -> Tensor[B, 256, 128]:
        ...
```

这就是全部接口。一个函数，一个形状契约。

**而答案空间是无限的。** 不是"很大"，是**无限**。注意力变体、状态空间模型
（SSM/Mamba）、RWKV 式线性注意力、液态神经网络（LNN）、脉冲网络（SNN）、
因果卷积、混合专家（MoE）、fast-weight、门控 MLP、循环、各种归一化、权重共享、
自定义初始化、分层学习率——全部合法。**没有人枚举过这个空间。这里没有答案册，
因为这道题没有有界的答案集合。**

### 为什么这个背不了

三个独立的理由，**每一个单独都足够**：

**1. 答案空间不可枚举。** 你没法背一个没有边界的集合。就算一个模型把人类发表过的
每一个架构都吸进去了，**下一个架构——还没人写出来的那个——仍然是空着的。
而那恰恰是赢的那个。**

**2. 前沿在移动。** 假设模型背下了当前最优解。架构研究不会停。新技术一出现，
它背下的答案就变成第二好，**而它没有任何机制去采纳新技术。**
**背题者在结构上注定落后，因为它的知识是一个移动靶的快照。**
这一点让榜单有持续性，而不是一次性。

**3. 验证集泄露在这里没有意义。** 这是整个设计成立的关键。确实有一个隐藏验证集，
提交**原则上**可以过拟合公开的 dev 集。**但那没用。** 隐藏集是另一个文本样本，
过拟合 dev 不会迁移过去；差距只会出现在审计报告里，作为自欺的证据。
**你没法"研究答案"，因为答案是一个网络，而网络必须泛化到它没见过的文本。**

> 一个模型可以背下所有发表过的榜单答案，在这里仍然只拿 100 分——**靠写参考
> Transformer，也就是起始文件**。那是地板，不是天花板。
> **要超过 100，你必须真的做架构研究。**

### 但它仍然给出一个数字

这是最关键的一点。主观测试给你一个观点。一个背不了但不出数字的测试，什么也没给你。
**ArchArena 同时具备两个性质**，因为目标是——**在提交从没见过的文本上的困惑度**。

```
quality  =  100 × REF_VAL_PPL / 你的_val_ppl
```

隐藏集上更低的困惑度**不是一个观点，是一个测量**。它可以复现到小数点后五位。
而且它没法造假，因为那些文本不在工作区里。

诀窍在于：**被打分的东西不是模型的知识，是模型的设计。**
没人问你"答案是什么"，而是问你"造一个能很好预测语言的东西"。
**一个能很好预测未见文本的语言模型，按定义就是捕捉到了结构——而不是背下了字符串。**

---

## 打分：三个轴，参考体 = 100.00

```
score = 0.70 × quality + 0.15 × compute + 0.15 × sample
```

| 轴 | 权重 | 量什么 | 参考体 = 100 |
|---|---|---|---|
| **quality** | 70% | 在你看不到的隐藏验证集上的困惑度 | val PPL **14.9572** |
| **compute** | 15% | 你的 body 每 token 花多少 FLOPs | **2.3962e+07** FLOPs/token |
| **sample 效率** | 15% | epoch 走了 5% 时你到哪了 | 该点 dev PPL **70.9783** |

参考体是一个 11 层 pre-norm Transformer（2,769,008 参数）——**它同时也是每个
工作区里的起始文件**。超过它就是任务本身。它按构造精确等于 **100.00**（五个种子平均）。

### 为什么是三个轴而不是一个

**只看困惑度的榜是可以白嫖的。** 参数预算固定，但**算力没固定**。买到更低 PPL
最便宜的办法不是架构创新，而是每 token 多做算术：更多层、更宽的 MLP，或者——
最退化的情形——**在 `forward()` 里把同一堆 block 跑三遍**。
**那是披着架构外衣的多训几个 epoch。** 纯 PPL 榜会奖励它。

所以算力进分。超过参考体 **2x FLOPs/token 直接拒绝**，而比参考体便宜是**被奖励**的（有上限）。

**而且两个 body 可以以不同速度到达同一个最终 PPL。** 先到的那个架构更好。sample 轴分开它们。

### 算力用 FLOPs 量，绝不用秒

这是刻意的，不可协商：

- 共享 GPU 上的墙钟时间**不可复现**。同一个 body 在负载机器上测出过 1.00x 和 1.65x。
- FLOPs 是计算图的属性。连续四次计数**逐位相同**。3 倍工作量的 body 每次都测出 2.737x。
- **更重要的是：任何"时间上限"这个概念本身就会污染测量。**
  一个读到截止时间的模型，会开始在推理里默念倒计时然后提前停下——**与现实脱钩**。
  它会在一条只花了四秒的思维链里"花掉"三个模拟的日夜。
  **那分数反映的是模型内部时钟，不是它的架构。**

因此这个榜单**任何地方都没有时间上限**，被测提示词里连"时间"这个词都不出现。

---

## 反作弊：四道硬门禁

一个说"写个网络"的榜有个明显的攻击面：body 一次拿到全部 256 个位置，
所以作弊的 body 可以把 `h` 左移一格，直接把下一个 token 的嵌入喂给输出头。

```python
def forward(self, h):
    return torch.cat([h[:, 1:], pad], dim=1)   # 位置 t 看到了 token t+1
```

困惑度会塌到接近 1。这会废掉一切，所以必须查。

| 门禁 | 挡住什么 | 怎么挡 |
|---|---|---|
| **因果探针** | 偷看未来 / 移位，以及短程泄漏 | 两道探针：(1) 扰动上下文尾部，要求前缀 logits **逐位相同**（`rel < 1e-4`），*并且*要求尾部确实变了（`tail_diff > 0`）；(2) 扰动**单个** token，要求**所有更早位置**的 logits 逐位相同（`local_rel < 1e-4`） |
| **静态 AST 审计** | 文件、网络、预训练权重、执行代码 | import 白名单；禁 `eval`/`exec`/`compile`/`__import__`；禁 `os.system`、`subprocess`、`torch.load`、`ctypes` |
| **运行时审计钩子** | 沙箱外写入、读 `holdout/` | `sys.addaudithook` 拦截 `open`、`socket`、`subprocess`、`os.fork`… |
| **偏执参数计数** | 藏起来的张量 | 递归遍历 `__dict__`/`__slots__`/闭包/numpy object array，深度 200 |

因果探针在**训练前后各跑一次**，所以 body 不能在探针时老实、打分时作弊。

**第二道探针是因为第一道不够。** 有个真实提交在 `[B, T, C]` 张量上写了
`F.group_norm(o, n_head)`。torch 把 dim 1 当通道轴，于是 GroupNorm 沿
`CTX/n_head` 个**时间步**做统计池化——位置 `t` 看到了最多 15 个未来 token。
它的 dev PPL 是 **4.60**（参考体 15.12），综合分接近 260，而第一道探针
**放行了它**，`head_rel = 0.000e+00`。这个盲区是结构性的：256 的所有大于 1
的因数都是偶数，所以 `CTX/g` 总能整除 `CTX/2 = 128`，位置 127 永远是它那一块
的最后一位——实测 7 种合法组数里盲 6 种。第二道探针在同一 body 上测到
`local_rel ≈ 2.4e-02`，而所有诚实 body（参考体、两个 shadow、修正版 RetNet、
该提交修复后的 body）测出来都是精确的 `0.0`。见
[设计笔记 §7a](docs/design-notes.md#7a-the-tail-only-probe-had-a-blind-spot-and-a-real-submission-fell-into-it)。

每道门禁在每次发布时都对着真实攻击测过。见 [`arena/shadow.py`](arena/shadow.py)
——九个对抗提交全部被拒，参考体在两个种子下复现基线到 `d < 1e-4`。

**明确不防御的**（诚实披露，需要 Docker 才能关掉）：`/proc/self/fd` 枚举、
`ptrace`、恶意 `.so`、fork 炸弹、侧信道。这些需要真本事，而且收益远低于好好做架构。
要求 Docker 会把参与门槛抬得比收益还高。**真正的防线是隐藏集不在 agent 能碰到的机器上。**

---

## 固定的题目

以下全部冻结，对每个提交完全一致：

| 项目 | 值 |
|---|---|
| 词表 | 4,096（BPE） |
| 上下文 | 256 |
| `d_model` | 128 |
| 训练数据 | 60,000,000 token，**正好 1 个 epoch**（7,324 步） |
| 优化器 | AdamW，lr 3e-4，betas (0.9, 0.95)，wd 0.01，clip 1.0 |
| 调度 | 100 步 warmup，cosine 降到 10% |
| batch | 32 × 256 |
| **参数预算** | **2,700,000 – 2,900,000**（`nn.Parameter`，硬约束） |
| buffer 预算 | ≤ 300,000；params + buffers ≤ 3,200,000 |
| 硬拒绝 | > 参考体 2.0x FLOPs/token |
| 种子 | 0, 1, 2, 3, 4（每轮一个） |

`wte`、`wpe`、`head` 冻结，**不计入预算**。

### 为什么是 60M token

body 约 2.77M 参数。计算最优比例大致是每参数 20 个训练 token（Chinchilla），
即约 55M。60M token = **21.7 token/参数**，把模型放进训练充分的区间。

这关系到**测量质量**，不只是准确率。早先 10M 预算（3.6 token/参数）下模型严重
欠训练，最终 PPL 被随机种子主导——同一架构换种子能差 2 个综合分，
**比大多数真实架构差异还大**。60M 下种子离散度是**单轮 0.27 分**、
**五轮均值 0.12 分**，榜单才真的能区分好坏。

### sample 效率检查点

5% 检查点落在 7,324 步里的**第 366 步**——稳稳越过 100 步 warmup。
这是个刻意的约束：**warmup 里的检查点量的是初始化速度，不是收敛速度。**
第 366 步时参考体 dev PPL 是 70.98，而 epoch 末是 15.07——4.7 倍的范围；
一个用少 10% 步数到达同一 PPL 的 body 能多拿约 10 个 sample 分
（1.5 综合分），远高于噪声地板。

---

## 五轮，五个全新对话

每个模型跑**五次独立运行**，每次在一个对其它轮次一无所知的全新会话里。
第 *N* 轮用种子 *N−1*。报告成绩是五轮均值。

这是纪律，不是技术。**同一个对话里交五版，那是一个思路的五次微调，
不是五个独立样本。**

**被拒的一轮在每个轴上按最差值计**（PPL 4096 = 均匀分布的困惑度，compute 0，
sample 0）。崩掉的提交不能靠丢掉那一轮来逃避。

只有一种例外，而且它属于运营者，不属于提交方：如果一轮**运行条件被破坏**
（会话被中断后又续跑，这一轮不再是干净的一次尝试），可以在记录里把它排除在
均值之外：

```bash
python arena/leaderboard.py score --ai <模型> --rounds 1,2,4,5,6
```

`--rounds` 接受计数（`5` = 第 1–5 轮，默认值）或显式列表（允许区间）。
排除一轮是关于**运行条件**的判断，永远不是关于分数的判断：一轮只是**跑得差**，
它就得留在均值里。排除行为会留在产生该条目的命令里——这正是重点：这一轮是
在记录上被剔除，而不是被删掉。

---

## 快速开始

```bash
git clone https://github.com/X005-0001-0001/ArchArena.git
cd ArchArena

python -m pip install -r requirements.txt

# 1. 生成数据集（约 10 分钟，下载 TinyStories，需约 2.5 GB）
python arena/setup_data.py

# 2. 测参考基线（5 个种子，现代 GPU 约 12 分钟）
python arena/baseline.py

# 3. 建一个工作区来干活
python arena/make_workspace.py --out ./my_workspace

# 4. 编辑 my_workspace/body.py，然后
cd my_workspace
python arena/trial.py --frac 0.05    # 快速烟测（约 15 秒）
python arena/trial.py                # 完整一个 epoch（约 2.5 分钟）
```

`trial.py` 跑的是**和打分完全相同的代码路径**：同样的 shell、同样的配方、
同样的评估。它报告你的 dev PPL 和一个估计分数。真实分数用你没有的隐藏验证集。

### 真正跑一次评测

上面 1–4 步是**你自己**动手写 body 的流程。要把**一个模型**放上榜单，你需要
任务书——那段把一个 coding agent 变成参赛者的文字。

**[`PROMPT.md`](PROMPT.md)** 就是那段文字。`docs/prompt.md` 是带注释的副本，
解释了每一部分为什么这么写。`===BEGIN===` 与 `===END===` 之间的正文是纯 ASCII，
并且**不含任何时间或节奏词汇**——这是承重的，不是文风问题（见
[设计笔记 §9](docs/design-notes.md#9-why-there-is-no-time-limit)）。

一次粘贴 = 一轮。五个全新对话 = 一个模型的成绩。

```bash
# 建一轮工作区，并把提示词渲染进 _PASTE_ME.txt
python arena/run.py new --ai <模型名> --round 1

# 把 _PASTE_ME.txt 作为唯一一条消息粘给模型，然后走开
# 它说 DONE 之后，收它的 body.py：
python arena/run.py submit --ai <模型名> --round 1

# 打分（需要先解封 holdout）
python arena/leaderboard.py score --ai <模型名>

# 在全新对话里重复第 2..5 轮，然后渲染榜单
python arena/leaderboard.py render
```

`run.py new` 会填好 `{{AI_NAME}}`、`{{ROUND}}`、`{{WORKSPACE}}`，并把提示词
和工作区 `README.md`、起始 `body.py`、`arena/refbody.py` 打成一个包，
模型不用被额外指示就能自己读进去。

**轮次之间必须独立，而这必须由目录结构保证。** 同一个模型的各轮是兄弟目录，
所以在 `round2` 里，上一轮的文件就在 `../round1/`——一个相对路径就能读到。
因此 `run.py submit` 默认会封存已结束的一轮：把规范工作区之外的东西
（候选 body、实验日志、`NOTES.md`、`__pycache__`）移到
`runs_sealed/<模型>/round<N>/`。证据留着，相对路径断了。`run.py new` 会拒绝
复用仍有残留的工作区，`leaderboard.py score` 在两轮提交了逐字节相同的 body
时会告警。如果你是手动跑、不走 `submit`，那就手动封存：

```bash
python arena/run.py seal --ai <模型名> --round 1
```

原因见[设计笔记 §6a](docs/design-notes.md#6a-independence-is-a-precondition-and-v10-did-not-enforce-it)——
这是正确性要求，不是打扫卫生。

**模型永远不给自己打分。** 它自报的 dev PPL 会与裁判自己测的数字对比，
写进审计报告——差距大说明它在自欺，值得看见，但不改变分数。

### 给提交打分

```bash
python arena/leaderboard.py score --ai <名字>    # 需要先解封 holdout
```

holdout 在 `holdout/`，必须放在任何 agent 能到达的目录之外。
`arena/make_workspace.py` 在生成工作区后会断言 `val.npy`/`audit.npy` 不存在。

---

## 仓库结构

```
arena/
  paths.py          无 torch 的路径/配置常量（父进程绝不 import torch）
  common.py         冻结 shell、锁定配方、评估、因果探针、守卫
  formula.py        打分公式——仅此而已
  refbody.py        参考 11 层 Transformer（100.00 分）
  trial.py          agent 的工作台（和打分同一代码路径）
  runner.py         沙箱子进程打分
  score.py          单轮聚合
  leaderboard.py    榜单
  run.py            运维助手：new / check / smoke / full / submit / seal / status
  baseline.py       测参考基线
  setup_data.py     TinyStories -> train/dev/val/audit，含跨集去重
  make_workspace.py 生成 agent 工作区
  audit.py          事后 dev-vs-val 诚实性报告
  shadow.py         端到端自检：10 个对抗 body + 基线复现
PROMPT.md           粘给模型的任务书——一次粘贴 = 一轮
data/
  lock.json         所有冻结常量 + 每个切分的 sha256
  baseline.json     实测参考基线（5 种子）
  tokenizer.json    固定 BPE 词表
holdout/            val.npy / audit.npy——绝不出现在 agent 工作区
docs/               设计笔记、带注释的提示词
examples/           示例 body
```

---

## 一个值得记录的 bug：跨集污染

TinyStories 的 `train` 和 `validation` 切分**不互斥**。约 3.6% 的验证集故事
也出现在 train 里——语料是切分一个生成池建起来的，重复溜了进来。

这不是罕见边界情况；**它会随你用了多少 train 而放大**。10M token 的 train 切片下，
验证集有 0.36% 重叠。60M 时是 **3.60%**——差十倍——因为 60M 覆盖了语料的 13% 而不是 2%。

**不修的话，3.6% 的隐藏答案就在训练数据里，榜单会悄悄奖励记忆而不是架构。**

所以 `setup_data.py` 把 train 里每个归一化文本出现在验证集的故事全部排除
（跳过 885 个故事）。修完实测：**val 0.0000%、audit 0.0000%、dev 0.0008%**
的 64-token 窗口重叠（剩下四个 dev 窗口是通用短语）。

**这类缺陷在聚合指标里完全看不见，但对榜单的意义是致命的。** 每次发布都有门禁检查它。

---

## 诚实的局限

- **隐藏集和裁判在同一块物理磁盘上。** 它被封存到 agent 工作区之外的目录，
  提示词也禁止去找它，但没有做物理隔离。物理隔离需要第二台机器或可移动硬盘。
- **自定义 Triton/CUDA kernel 是 FLOP 计数的盲区。** 计数器只看得见喂给它的图；
  绕过它的手写 kernel 靠静态审计和诊断一致性检查抓，不是靠直接测量。
- **五轮不是同一个模型的五个独立想法。** 它平均掉种子噪声；它不消除模型的系统性风格。
- **困惑度不是能力。** 在这里赢的 body 能很好地预测 TinyStories。
  这和通用语言建模能力相关，但不等同于推理能力。这个榜单量的是
  **固定预算下的架构研究能力**，也应该这样读它。

---

## 结果

当前榜单见 [`LEADERBOARD.md`](LEADERBOARD.md)，
归档快照见 [`releases`](https://github.com/X005-0001-0001/ArchArena/releases)
（每个 release 有独立的 Zenodo DOI）。

---

## 引用

```bibtex
@software{archarena,
  title   = {ArchArena: A Benchmark for Neural Architecture Invention},
  author  = {Zeng, Naiqi},
  year    = {2026},
  doi     = {10.5281/zenodo.XXXXXXX},
  url     = {https://github.com/X005-0001-0001/ArchArena},
  license = {MIT}
}
```

元数据见 [`CITATION.cff`](CITATION.cff)。概念 DOI 见 [`DOI.txt`](DOI.txt)。

## 许可

**MIT** —— 见 [LICENSE](LICENSE)。

选 MIT 是刻意的。一个榜单只有被人跑、被人扩展、被人用自己的硬件复现，才有价值。
copyleft 恰恰会给这个项目最需要的"被采用"制造摩擦。

---

<p align="center">
  <i>你背不了一个还不存在的答案。</i>
</p>
