---
title: "ReasVQA-Advancing-VideoQA-with-Imperfect-Reasoning-Process"
source: https://aclanthology.org/2025.naacl-long.82.pdf
model: agnes-2.5-flash
chunks: 1
summarized_at: "2026-09-01 17:00:12"
field: "视频理解与问答"
keywords: ["VideoQA", "过程监督", "多模态大语言模型", "推理生成", "多任务学习"]
innovations: ["首次将过程监督引入VideoQA，利用MLLM生成的不完美推理过程指导小模型训练", "提出三阶段框架：推理生成、关键词匹配精炼、多任务联合学习", "在NExT-QA、STAR、IntentQA三个基准上取得SOTA，复杂推理子集提升9.3%"]
benchmarks: ["NExT-QA", "STAR", "IntentQA"]
---

# 论文速读：ReasVQA-Advancing-VideoQA-with-Imperfect-Reasoning-Process

## 一句话总结
本文提出 ReasVQA 方法，利用多模态大语言模型（MLLMs）生成的、可能不完美的视频推理过程，经关键词匹配精炼后，通过多任务学习同步训练 VideoQA 模型的答案预测与推理生成，在 NExT-QA、STAR、IntentQA 三个基准上均取得新的 SOTA。

## 研究问题与动机
1. **VideoQA 需要复杂时空推理**：视频数据包含时空信息，现有方法直接将帧映射到答案，缺乏显式分解复杂视觉内容的能力，在涉及因果、时序关系时表现不足。
2. **过程监督潜力未充分挖掘**：在数学等领域，过程监督（对中间推理步骤进行监督）已证明有效，但获取准确标注的推理过程成本高昂，难以规模化应用于 VideoQA。
3. **MLLM 生成的推理过程存在错误**：当前 SOTA MLLM（如 InternVL）在零样本下生成推理的最终答案准确率不足 70%，直接将这些有缺陷的合成推理数据输入 VideoQA 模型会传播错误。
4. **核心挑战**：如何弥合不完美推理步骤与真实答案之间的一致性冲突，并有效利用这些推理过程指导 VideoQA 模型训练。

## 核心贡献（创新点）
1. **提出 ReasVQA 三阶段框架**：利用 MLLM 生成推理、关键词匹配精炼推理过程、多任务学习将推理指导 VideoQA，证明即使不完美的推理数据也能显著提升性能。
2. **首次将过程监督引入 VideoQA**：区别于以往仅关注最终答案监督的工作，本文通过解耦推理步骤与结论，使模型能够学习逻辑推理过程。
3. **多任务学习缓解错误推理的负面影响**：设计加权联合损失函数，同时优化 QA 答案预测和推理生成任务，通过调节权重平衡结果监督与过程监督。
4. **全面实验验证与 SOTA 提升**：在三个主流 VideoQA 基准上取得显著提升（NExT-QA +2.9, STAR +7.3, IntentQA +5.9），并在不同模型架构（encoder-decoder 与 decoder-only）及规模下验证泛化性。

## 方法详解
**整体流程分为三个阶段**（见图 1）：

1. **推理生成（Reasoning Generation, RG）**：
   - 使用 SOTA MLLM（InternVL）作为推理生成器，对视频 $v$ 和问题 $q$ 生成详细推理过程 $r$。
   - 视频均匀采样 $N$（默认 $N=4$）帧输入 InternVL(26B)。
   - 根据推理过程中包含的预测答案 $\hat{a}$ 与真实答案 $a$ 是否一致，将推理过程分类为 **正确推理（Correct Reasoning, CR）** 或 **错误推理（Incorrect Reasoning, IR）**。

2. **推理精炼（Reasoning Refinement, RR）**：
   - 目标：解耦推理步骤与最终结论，保留有价值推理过程，过滤可能引入偏差的错误信息。
   - **关键词匹配过滤**：移除所有包含结论或预测答案的句子（固定模式如 `###Answer:`、`Therefore, the correct answer is` 等）。
   - 对于错误推理（IR），进一步移除包含**真实答案**的词汇，使模型专注于逻辑流而非正确答案。
   - 精炼后的推理记为 $\hat{r}$，称为“不完美推理过程”。

3. **从推理中学习（Learning from Reasoning, LR）**：
   - **单任务学习（STL）baseline**：将精炼推理 $\hat{r}$ 与真实答案 $a$ 拼接为 $\hat{r}_a$，用交叉熵损失 $\mathcal{L}_{st} = \mathcal{C}(f(v,q), \hat{r}_a)$ 训练。但推理中可能仍有不一致，学习困难。
   - **多任务学习（MTL）主方案**：让 VideoQA 模型 $f(\cdot)$ 同时执行 QA 任务和推理重建任务，损失函数为：
     $$\mathcal{L}_{mt} = \alpha \cdot \mathcal{C}_{qa}(f(v,q), a) + \beta \cdot \mathcal{C}_{rea}(f(v,q), \hat{r})$$
     其中 $\alpha + \beta = 1$，$\mathcal{C}_{qa}$ 和 $\mathcal{C}_{rea}$ 分别为 QA 和推理生成的交叉熵损失。
   - **模型实现**：默认使用 BLIP-FlanT5（ViT-G 视觉编码器 + FlanT5-3B 语言模型），仅微调模态投影层和 LoRA 权重。

## 实验与结果
**数据集与评估**：
- **NExT-QA**：5.4k 视频，52k QA 对，题型包括时序（Tem）、因果（Cau）、描述（Des）。
- **STAR**：22k 视频，60k 问题，题型包括交互（Int）、序列（Seq）、预测（Pre）、可行性（Fea）。
- **IntentQA**：4.3k 视频，16k 问题，侧重意图推理。
- 评估指标：答案准确率（越高越好）。

**主要结果**（Table 1, 2）：
- **NExT-QA**：ReasVQA (3B) 总准确率 **77.0%**，相比其他 3B FlanT5 基线（最高 VidF4 74.1%）提升 **+2.9%**。
- **STAR**：ReasVQA 总准确率 **74.5%**，相比其他 3B 模型提升 **+7.3%**。
- **IntentQA**：ReasVQA 总准确率 **77.0%**，相比 SOTA（LVNet 71.1%）提升 **+5.9%**，尤其在“How”题型上达到 93.3%。
- **复杂推理子集**：在 NExT-QA 的 ATP-hard 子集（仅含需要多帧推理的难题）上，相比 VideoAgent 提升 **+9.3%**（Table 6）。

**泛化性验证**（Table 3）：
- 适配 decoder-only 架构 LLaVA-OV：0.5B 模型平均提升 +2.5%，7B 模型平均提升 +2.3%，证明方法不依赖特定架构且可随模型规模扩展。

**关键数字**：
- InternVL(26B) 零样本推理生成准确率：NExT-QA 67.0%、STAR 69.8%、IntentQA 69.0%（Table 4），即约 30% 推理包含错误。
- 最优超参：$\alpha = \beta = 0.5$（Table 5, Figure 4）。

## 相关工作脉络
1. **传统 VideoQA 方法**：如 Just Ask、All-in-One、MIST、HiTeA、InternVideo 等，依赖注意力、记忆模块或图神经网络，缺乏显式推理能力，性能在复杂问题上遇到瓶颈。
2. **LLM/MLLM 增强 VideoQA**：如 LLaMA-VQA、SeViLA、VidF4、ViLA 等，使用大语言模型作为答案生成器，但仍以最终答案监督为主，未显式建模推理过程。
3. **过程监督**：在数学推理领域（Lightman et al., 2023; Uesato et al., 2022）已证明过程监督优于结果监督，但本文首次将其引入 VideoQA。
4. **MLLM 合成数据生成**：如 LLoVi、Q-ViD、MotionEpic 等利用 LLM/MLLM 生成描述或分解子问题，但主要依赖最终结果监督，本文聚焦于利用推理过程本身。
5. **本文定位差异**：不同于上述工作直接信任 MLLM 输出或仅关注最终答案，本文正视合成推理的错误性，通过精炼解耦推理步骤与结论，并以多任务学习同时利用结果监督与过程监督。

## 局限性与未来方向
- **依赖 MLLM 生成质量**：尽管精炼过滤了部分错误，但 MLLM 产生的错误或偏见推理仍可能对整体性能产生负面影响。
- **精炼策略相对简单**：目前仅通过关键词匹配移除结论句子，可能丢失一些有价值的上下文信息。
- **未来方向**：探索更高质量的推理生成策略（如微调生成器、引入验证机制）、开发更精细的推理精炼方法（如语义级过滤、冲突检测），并将框架扩展到其他多模态任务（如视频描述、时序定位）。

## 研究启发与可借鉴点
1. **大模型生成 + 小模型精炼 + 多任务学习**范式可迁移至其他需要推理的多模态任务（如文档 QA、医学影像分析），利用大模型合成数据缓解标注成本，同时通过精炼和多任务学习降低错误传播风险。
2. **过程监督与结果监督的加权联合损失**：在训练数据存在噪声或不完美的场景下，同时优化最终答案和中间推理步骤，可提高模型鲁棒性；权重 $\alpha/\beta$ 的调优策略值得借鉴。
3. **简单关键词匹配实现“推理‑结论解耦”**：无需复杂模型即可过滤掉推理中的答案句子，保留推理链结构，该方法成本低且有效，可应用于其他 Chain-of-Thought 数据清洗场景。
4. **跨架构验证泛化性**：在 encoder‑decoder（FlanT5）和 decoder‑only（LLaVA‑OV）两种架构上均验证方法有效性，增强了结论的可信度，后续工作也可沿用此验证策略。
5. **复杂推理子集评估**：使用 ATP‑hard 子集专门评估模型在难题上的表现，能更细致地反映方法对推理能力的提升，该评估设计可参考。

## 关键术语表
- **VideoQA（Video Question Answering）**：视频问答任务，要求模型理解视频内容并回答相关问题。
- **MLLM（Multimodal Large Language Model）**：多模态大语言模型，能够处理文本、图像、视频等多种模态输入的大规模语言模型。
- **过程监督（Process Supervision）**：对模型推理的中间步骤进行监督，而非仅监督最终输出结果。
- **多任务学习（Multi-task Learning, MTL）**：同时训练模型完成多个相关任务，共享表示以提升泛化能力。
- **推理精炼（Reasoning Refinement）**：通过关键词匹配等方法过滤推理过程中的结论句子，保留推理步骤。
- **正确推理/错误推理（CR/IR）**：根据 MLLM 生成的推理中预测答案是否与真实答案一致进行的分类。
- **BLIP‑FlanT5**：本文使用的 VideoQA 骨干模型，由 ViT‑G 视觉编码器和 FlanT5‑3B 语言模型组成。
- **LoRA（Low‑Rank Adaptation）**：低秩适应技术，用于高效微调大语言模型。

## 可复现要素
- **数据集**：NExT‑QA、STAR、IntentQA 均已公开。
- **代码/权重**：论文声明训练代码基于 LAVIS 和 transformers 库实现，**将随后开源**；模型权重未明确说明开源状态。
- **关键超参**：
  - 推理生成器：InternVL(26B)，均匀采样 4 帧。
  - 骨干模型：BLIP‑FlanT5（ViT‑G + FlanT5‑3B），仅微调模态投影层和 LoRA 权重。
  - 训练超参：AdamW 优化器，最大学习率 3e‑5，batch size 8，训练 10 个 epoch，余弦学习率调度。
  - MTL 损失权重：默认 $\alpha = \beta = 0.5$。
  - 设备：NVIDIA H800 (80GB) GPU。
