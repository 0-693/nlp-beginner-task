# 任务五报告：基于神经网络的字符级语言模型（LSTM/GRU）与困惑度

## 0. 知识点

### 0.1 语言模型与困惑度（Perplexity）

* **语言模型目标**
  给定前缀 $x_{<t}$，估计下一个符号（本任务是**字符**）的条件概率：

  $$
  p(x_{1:T})=\prod_{t=1}^{T} p(x_t \mid x_{<t}).
  $$

  训练时最小化**平均负对数似然（交叉熵）**：

  $$
  \mathcal{L} \;=\; -\frac{1}{N}\sum_{n=1}^{N}\sum_{t} \log p_\theta\!\big(x^{(n)}_t \mid x^{(n)}_{<t}\big).
  $$

  实现上用**右移预测**：输入是序列 $[x_1,\dots,x_{T-1}]$，目标是 $[x_2,\dots,x_T]$。

* **困惑度定义与意义**
  困惑度是交叉熵的指数：

  $$
  \mathrm{PPL}=\exp\!\big(\text{平均交叉熵}\big).
  $$

  直观理解：**模型在每步“平均有多少个等可能的选择”**；越低说明分布越集中、预测越准。

  * 字符级 LM 的 PPL 是**每字符困惑度**（与词级 PPL 不可直接横向比较）。
  * 也常报告 **bits-per-char**：$\text{BPC}= \text{CE}/\ln 2$，与 PPL 的关系是 $\mathrm{PPL}=e^{\text{CE}}$。

* **计算要点（避免陷阱）**

  * **忽略 padding**：`CrossEntropyLoss(ignore_index=pad_idx)`，只统计有效 token。
  * **分母对齐**：若目标长度为 $T-1$（右移后少一步），分母应为**有效目标 token 总数**而不是原长度和；否则 PPL 会被轻微低估/高估。
  * **EOS 的处理**：在数值化时末尾追加 `EOS`，评估时目标通常包含 `EOS` 的预测；统一规范即可。
  * **稳定训练**：RNN 常配合 **按长度排序 + pack**、**梯度裁剪**、**学习率衰减**，防止梯度爆炸与不收敛。

---

### 0.2文本生成（Decoding / Sampling）

* **基本流程**

  1. 选定**起始提示**（prompt/起始字符）；
  2. 前向得到当前步 logits；
  3. 将 logits 变成分布并**选下一个字符**；
  4. 追加到序列，更新隐状态，直到命中 `EOS` 或达到上限。

* **常见策略**

  * **Greedy**：每步取最大概率项，确定性强但易**重复/僵化**。
  * **温度采样（temperature $\tau$**）：

    $$
    p_i \propto \exp\!\big(\tfrac{\text{logit}_i}{\tau}\big).
    $$

    $\tau\!\downarrow$（如 0.7）更保守、连贯；$\tau\!\uparrow$（如 1.2）更发散、多样。
  * **Top-k**：只在概率最高的 k 个符号中采样，抑制尾部噪声。
  * **Top-p（Nucleus）**：在累计概率 ≥ p 的最小集合里采样，**自适应**控制多样性（常用 $p=0.9$）。
  * **Beam Search**：保留多条高分前缀搜索，适合结构化生成；字符级诗歌更常用采样而非 beam。

* **工程细节与小技巧**

  * 推理时 `model.eval()` + `torch.no_grad()`。
  * 设定**最大生成步数**，以防未触发 `EOS` 时无限循环。
  * 可加入 **重复惩罚** / 禁止短周期 n-gram 重复，缓解“打转”。
  * 通过**固定随机种子**复现实验；对比不同 $\tau$/top-k/top-p 的风格差异。
  * 起始提示很关键：同一模型在不同起始字符下风格可能截然不同。


---

## 1. 任务概述

基于《神经网络与深度学习》第 6、15 章，实现**字符级语言模型**，分别以 **LSTM/GRU** 训练并用**困惑度**评估，同时进行**温度采样**文本生成。实现使用 PyTorch，训练脚本与模型结构在 `main.py / models.py / utils.py / test.py` 中。

## 2. 数据与预处理

* **数据**：`poetryFromTang.txt`，以**空行分隔**每首诗。
* **读取**：`read_data(path, max_length)` 顺序读取行；遇空行将当前诗加入样本列表（遵循现有代码的长度判断与“末尾不再检查”的行为）。
* **词表**：基于训练集统计频次，构建 `stoi/itos`；特殊符号含 `<pad>`、`<unk>` 与 `eos_token`。
* **数值化**：序列末尾**追加 EOS**，便于明确终止。
* **批处理**：自定义迭代器将样本转为张量并 **pad 对齐**，在 batch 内**按长度降序**，返回 `(padded_ids, lengths)`；损失计算时忽略 `<pad>`。

> 注：你的实现移除了 `torchtext.legacy` 依赖，改为纯 PyTorch + 自定义轻量组件（`Field/Vocab` 替身与 `BucketIterator` 替身），对外接口保持原样。

## 3. 模型设计

### 3.1 网络结构

* 嵌入层：`nn.Embedding(vocab_size, embed_size)`
* 循环层：

  * **LSTM 版本**：`nn.LSTM(embed, hidden, num_layers, batch_first=True, dropout=...)`
  * **GRU 版本**：`nn.GRU(...)`（与 LSTM 可互换）
* 输出层：`nn.Linear(hidden, vocab_size)` 产生每步的 logits。

### 3.2 前向与打包

* 输入序列（去掉最后一个字符）→ Embedding → `pack_padded_sequence` → RNN → `pad_packed_sequence` → Linear 输出 logits。
* 目标序列是输入**右移一位**的版本；长度也相应减 1。

## 4. 训练与评估

### 4.1 损失与优化

* 损失：`CrossEntropyLoss(ignore_index=pad_idx, reduction="sum")`，对 batch 的有效 token 求和。
* PPL 计算：`exp(total_loss / total_tokens)`，其中 total\_tokens 为有效 token 数（不含 pad）。
* 优化器：Adam；配合**学习率衰减**与**梯度裁剪**（如 `clip_grad_norm_=5`）稳定训练。

### 4.2 验证/测试

* 验证与测试流程与训练一致，只做前向与损失累计。
* 报告**Dev/Test PPL** 作为核心指标。



## 5. 文本生成

* 交互式输入**起始字符**；若不在词表则随机挑一个有效字符作为开头。
* 维护 RNN 隐状态，逐步前向得到 logits，除以温度后 softmax 得到分布，`multinomial` 采样下一个字符。
* 直到采到 **EOS** 或达到最大步数，输出整段文本。
* **温度建议**：$\tau=0.8\sim1.0$ 常较自然；想更稳定可降到 0.7；想更发散可升到 1.2。

## 6. 实验配置与可复现性（示例）

* 嵌入维度 300，隐藏维度 512，层数 2，dropout 0.2
* Batch size 128，Epoch 500，学习率 0.01（带衰减），梯度裁剪 5
* 最大长度 128，温度 0.8，设备 CPU（可切 CUDA）
* 划分：train/dev/test = 8/1/1；词表基于训练集构建。

## 7. 结果呈现与分析建议

* **训练/验证 PPL 曲线**：应随 epoch 下降并趋稳；若震荡，尝试减小 lr 或增大 clip。
* **LSTM vs GRU 对比**：报告各自的 Dev/Test PPL，并附几段生成样例（固定温度与起始字符）。
* **生成可读性**：展示多温度对比（0.7/1.0/1.2）以体现多样性与合理性的平衡。

## 8. 注意点与可改进方向（不影响本次复现）

1. **分母对齐**：将 `total_tokens` 改为 $\sum(\text{lens}-1)$ 更严谨；或在构造 inputs/targets 时统一显式长度。
2. **`pad_packed_sequence` 参数**：建议显式 `batch_first=True`，避免张量形状歧义。
3. **真正字符级**：若当前把“行”当 token，可改为对每行**逐字符拆分**再拼接（会拉长序列，注意 `max_length` 与 EOS）。
4. **采样策略**：可加入 top-k / nucleus (top-p) 采样，与温度联合调参提升生成质量。
5. **正则与优化**：Label smoothing、学习率 warmup、梯度累积、小批次混合精度（AMP）等都能改善稳定性与效率。

## 9. 小结

本任务实现了基于 **LSTM/GRU 的字符级语言模型**，完整覆盖**数据读取—词表与数值化—变长批训练—交叉熵优化—困惑度评估—温度采样生成**的链路。在 `poetryFromTang.txt` 上可收敛并生成风格化文本。报告首先阐明了核心**知识点**（语言模型、交叉熵与困惑度、LSTM/GRU、温度采样、pack+padding 等），随后结合你的代码结构说明实现细节与实验建议。若进一步扩展，建议严谨处理 token 计数、加入更丰富的采样与正则策略，并系统对比 LSTM 与 GRU 的 PPL 与生成效果。

