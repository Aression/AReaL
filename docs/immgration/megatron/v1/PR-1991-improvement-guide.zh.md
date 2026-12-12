# PR #1991 改进指导书｜Megatron Actor 的 Score Centering

适用范围为 [areal-project/AReaL#1991](https://github.com/areal-project/AReaL/pull/1991)，审查基线为 [32ea6608](https://github.com/areal-project/AReaL/tree/32ea6608f7b39b1468f0fb544394cffb85a78d49)，目标分支为 `ascend`。下文链接固定在该提交。代码修改应在 PR 开发分支完成，本文仅记录审查结论与验收方案。

**建议先验证词表归一化，再跑 TP × CP 梯度对照，最后复核 30B 实验。** 现有结果足以说明部分并行配置能运行。要判断增益来自哪一项改动，还需要隔离损失函数、词表补齐和校正项的影响。

| 顺序 | 交付内容 | 完成标志 |
| --- | --- | --- |
| 1 | 词表边界与归一化 | TP1、TP2 的有效 token 得分及梯度与稠密参考一致，补齐列梯度为零 |
| 2 | 配置校验与诊断 | 不支持的组合提前失败，提示词、工具返回和补齐行不触发覆盖率误报 |
| 3 | CP 测试与性能 | 修复测试桩，在真实进程组上验证还原顺序和反向传播，关闭 SC 时不执行新增切分 |
| 4 | Ascend 实验与文档 | 记录并行拓扑、误差、对照组配置和实际完成步数，中英文说明一致 |

## 一、先处理影响训练结果的问题

### 1.1 P1｜单卡路径拒绝落在补齐区的 token ID

定位：[score_centering.py 第 176–189 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/utils/score_centering.py#L176-L189)、[score_centering.py 第 239–244 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/utils/score_centering.py#L239-L244)、[score_centering.py 第 376–395 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/utils/score_centering.py#L376-L395)。

**触发条件。** 模型词表有 24 个 token，LM Head 输出宽度为 32。传入 ID 24 时，TP1 可以成功执行 `gather`，但取到的值为 `-inf`。若这个 ID 对应有概率质量的采样头，校正项就可能出现非有限值。TP 多卡路径已有真实词表边界检查。

**修改步骤**

1. 在 `selected_logprobs` 已校验 `vocab_size` 后、进入分块计算前，对合并后的 labels 和 head IDs 做统一检查。复用 TP 路径的断言与错误信息，避免逐块调用 `.item()`。
2. 保留补齐列遮罩。行补齐沿用合法占位 ID 0 和采样对数概率 `-inf`。禁止把非法 ID 截断成合法 ID。
3. 在 [test_score_centering.py 第 110–137 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/tests/test_score_centering.py#L110-L137) 增加参数化用例。分别把非法值放入标签和头部 ID，覆盖 `-1, 23, 24, 31, 32`。其中只有 23 应通过。有效行的熵和校正项应有限。

### 1.2 P1｜确认 SC 开关不会同时改变词表归一化

定位：[megatron_engine.py 第 3754–3781 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L3754-L3781)、[megatron_engine.py 第 3998–4008 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L3998-L4008)、[vocab_parallel.py 第 261–308 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/utils/functional/vocab_parallel.py#L261-L308)。

**条件性风险。** SC 路径只在真实词表上归一化，普通路径对输入的整个词表维度求和。只有额外列仍有概率质量时，两者才会产生差异。应先查实测模型最终输出的有效宽度与补齐列数值，现有材料无法证明该差异影响了已报告的 30B 结果。

**最小复现。** 取一行 logits 为 `[0, 0, 0, 0]`，真实词表宽度为 3，标签为 0。真实词表归一化得到 `-log(3)`，全宽归一化得到 `-log(4)`。即使校正项为零，二者的标签梯度也不同。

**修改与验收**

- 用同一批 logits 分别运行 SC 和普通路径。先对比采样 token 的对数概率、熵和梯度。对照时令采样头来自真实词表上的训练分布，使用相同的 REINFORCE 目标和固定优势。
- 若普通路径确实计入补齐列，给普通路径传入真实词表宽度，并按 TP 组内 rank 计算每个分片的有效列。覆盖 MAX、分母 SUM、熵和反向传播。避免熵计算中出现 `0 × -inf`。同时检查 [megatron_engine.py 第 4072–4086 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L4072-L4086) 的前向打分路径。
- 对无补齐的模型保留现有行为。若决定单独修复普通路径，先在实验中选用无补齐配置或为两组统一归一化，并在 PR 写明边界。不要仅为匹配旧路径而放开 SC 的补齐列。

### 1.3 TP 分片回归用例

定位：[test_score_centering_tp_shards.py 第 30–82 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/tests/test_score_centering_tp_shards.py#L30-L82)、[score_centering.py 第 245–293 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/utils/score_centering.py#L245-L293)。

现有测试把 32 列等分为两个分片，未覆盖最后一片部分无效的情况。建议保留原用例，增加以下固定样本。

| 项目 | 设置 |
| --- | --- |
| 分片 | TP=2，每片宽 16，真实词表 29，物理宽度 32 |
| 边界 | 有效 ID 取 0、15、16、28，非法 ID 取 29、31、32 |
| 补齐列 | 把最后三列设为 80，确保漏掉遮罩时能稳定复现 |
| 行与分块 | 6 行，chunk size 为 4，覆盖最后一个非完整分块 |
| 采样头 | 同一行跨两个分片，至少一行标签也在头部集合内；另设一行头部全部归同一 rank |
| 反向 | 每行使用不同的非零优势，构造与训练分布不同的采样头，分别覆盖 none、tis、mis |

稠密参考先截取前 29 列，再独立计算 `log_softmax`、熵、头部质量和校正项。每个 rank 都应得到相同的选中值。对比本地梯度与稠密梯度的对应切片，补齐列梯度应为零。保留显式 TP 组、SUM 的本地恒等反向和检查点重算时的集合通信顺序。目前没有证据表明需要把梯度再乘或除以 TP 大小。

## 二、配置校验与运行时保护

### 2.1 P2｜在配置加载时拒绝蒸馏

定位：[cli_args.py 第 2147–2154 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/api/cli_args.py#L2147-L2154)、[cli_args.py 第 3921–3936 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/api/cli_args.py#L3921-L3936)、[rl_trainer.py 第 848–861 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/trainer/rl_trainer.py#L848-L861)、[actor.py 第 860–865 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/trainer/ppo/actor.py#L860-L865)。

允许 Megatron 后，`actor.use_score_centering=true` 与 `teacher` 可以同时通过配置。训练器会初始化教师并计算 `teacher_logp`，随后首次更新就会在损失函数中失败。建议在能同时访问两者的 `PPOConfig.__post_init__` 加入：

```python
if self.actor.use_score_centering and self.teacher is not None:
    raise ValueError(
        "Score centering does not support distillation. "
        "Remove teacher or disable actor.use_score_centering."
    )
```

在完整 PPO 配置层覆盖混合路由与按域路由。验证关闭 SC 后合法教师配置仍可加载，并保留损失层兜底检查。

### 2.2 P2｜手工构造的 critic 也要拒绝 SC

定位：[megatron_engine.py 第 3677–3699 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L3677-L3699)、[megatron_engine.py 第 3884–3910 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L3884-L3910)。

当前运行时检查位于 `if not self.config.is_critic` 内，手工构造的 critic 会绕过该检查。建议在模型初始化且相关字段就绪后统一检查，或在损失计算入口、零权重提前返回及角色分支之前调用。给校验函数增加 `is_critic` 判断，所有检查通过后才缓存成功。

验收时直接构造绕过 dataclass 的配置，分别传入零权重和正权重微批。两者都应给出相同的角色错误，失败后不得置位 `_sc_support_checked`。普通 critic 在 SC 关闭时行为保持不变。

### 2.3 P2｜区分替换 LM Head 与按序列分块计算损失

定位：[cli_args.py 第 983–990 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/api/cli_args.py#L983-L990)、[cli_args.py 第 2020–2026 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/api/cli_args.py#L2020-L2026)、[megatron_engine.py 第 1513–1519 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L1513-L1519)、[megatron_engine.py 第 3903–3909 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L3903-L3909)。

| enable_chunked_logits | lm_head_loss_chunk_size | 本 PR 建议 |
| --- | --- | --- |
| false | 0 | 正常支持 |
| true | 0 | 仍可产生本地 logits。若维持暂不支持的范围，把报错改为当前未验证此 LM Head 组合 |
| true | 正数 | 隐藏状态进入分块损失路径，缺少直接打分所需的完整本地 logits，继续拒绝 |
| false | 正数 | 保留 Megatron 原有配置错误 |

同步更新配置层、引擎层和测试断言。若计划开放第二行，先验证精度、存储复用及反向梯度，避免仅删除报错。

## 三、CP 行对齐与诊断

### 3.1 P2｜修复会提前失败的测试，再做真实还原

定位：[test_score_centering_megatron.py 第 119–131 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/tests/test_score_centering_megatron.py#L119-L131)、[test_score_centering_megatron.py 第 215–272 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/tests/test_score_centering_megatron.py#L215-L272)、[megatron_engine.py 第 3839–3861 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L3839-L3861)。

1. 在 `_StubEngine.config` 增加 `is_critic=False`。测试调用真实损失入口时会先读取该字段。在安装 Megatron 的环境确认此用例执行到最后一个断言，单独记录跳过数量。
2. 保留现有 mock 用例用于检查函数是否被调用。另加一个真实进程组用例，直接调用切分、通信、还原和去补齐函数。现有 mock 把三个操作都替换成恒等映射，无法识别顺序错误。
3. 用两条原长分别为 5、9 的序列，设 TP=2、CP=2。按 8 对齐后长度为 8、16，再附加 8 行批次补齐。构造 `old_cu_seqlens=[0,5,14]`、`padded_cu_seqlens=[0,8,24,32]`、`padding_length=8`。为每个有效行编码唯一的序列号和位置。
4. 独立检查第一条补齐序列的行号。CP rank 0 应拿到 `[0,1,6,7]`，rank 1 应拿到 `[2,3,4,5]`。同一 CP 分区内各 TP rank 的标签、头部 ID 和掩码必须相同。[actor.py 第 339–345 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/trainer/ppo/actor.py#L339-L345) 已将头部左移一次，引擎不得重复移动。
5. 还原后 logprobs、entropy、correction、rho、q_mass、p_mass 都应有 14 行且逐行对应原始顺序。比较生成位置的标签，排除序列末端无损失位置。使用不相等的逐行优势，确保交换两行会导致测试失败。
6. 在同一全局样本和损失权重下，将最终参数梯度与 CP1 对照。分别覆盖普通归一化和 `calculate_per_token_loss=True`。[packed_context_parallel.py 第 209–225 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_utils/packed_context_parallel.py#L209-L225) 的可微 all-gather 反向包含求和，需连同 [megatron_engine.py 第 4031–4046 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L4031-L4046) 的损失缩放一起检查。不要仅根据中间张量上的倍数改动梯度缩放。

### 3.2 P2｜覆盖率只统计有效生成位置

定位：[score_centering.py 第 137–152 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/utils/score_centering.py#L137-L152)、[fsdp_engine.py 第 2256–2258 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/fsdp_engine.py#L2256-L2258)、[megatron_engine.py 第 4015–4016 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L4015-L4016)。

提示词、工具返回和补齐行的采样头通常为 `-inf`，对应质量为零。例如 20 行提示词和 80 行满覆盖的回答会算出 0.8，从而消耗一次性告警。

- 给 `warn_mass` 增加与当前行布局一致的 `loss_mask`。FSDP 传真实 token 掩码，Megatron 还原前传 CP 本地掩码。若在还原后统计，必须改用全局掩码。
- 先拉平成一维，检查行数，再按布尔掩码筛选。空集合直接返回，不设置已告警标记。保留原来的抽样间隔。
- 加入三组测试：混合提示词且回答满覆盖不告警；当前 rank 全为补齐行不告警；后续有效回答覆盖率低时只告警一次。低 top-k 覆盖率也可能来自分布分散，告警应避免直接断定传输损坏。

### 3.3 P3｜关闭 SC 时跳过新增的 CP 切分

定位：[megatron_engine.py 第 1662–1675 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_engine.py#L1662-L1675)、[packed_context_parallel.py 第 111–130 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/engine/megatron_utils/packed_context_parallel.py#L111-L130)。

在新增的三个字段循环外判断 `getattr(self.config, "use_score_centering", False)`。保留原有 labels 切分和 CP 元数据。用带 `loss_mask` 的普通微批记录切分调用，关闭 SC 后只应保留原有标签切分，避免额外分配和设备同步。

## 四、Ascend 验收与实验归因

### 4.1 先跑小规模对照

在含 PR 代码的开发分支执行。下列命令只覆盖 CPU、Gloo 和依赖已安装时的引擎测试，不能替代 Ascend 多进程验证。

```bash
python -m pytest -q -rs tests/test_score_centering.py \
  tests/test_score_centering_megatron_config.py \
  tests/test_score_centering_megatron.py \
  tests/test_score_centering_tp_shards.py
```

[PR 实验说明](https://github.com/areal-project/AReaL/pull/1991) 已报告单机 8 个 Ascend die 上的 DP、TP、PP、EP 冒烟结果，CP 大于 1 的端到端验证仍待完成。以下为建议新增的验收任务，均未在本次审查中实跑。

| 任务 | 输入与对照 | 必须记录 |
| --- | --- | --- |
| A. TP1 → TP2 | 固定小模型、相同权重、部分补齐的词表、跨分片头部 | 有效列最大误差、补齐列梯度、熵、各 rank 选中值 |
| B. CP1 → CP2 | 第 3.1 节的不等长序列，采用非零校正 | 还原行号、掩码、六组逐行值、反向后的参数梯度 |
| C. TP2 × CP2 | 相同全局 batch，固定标签和采样头，在真实 HCCL 组上跑完整更新 | 各组 rank 映射、是否超时、梯度范数比、一步更新后的参数差 |
| D. PP、EP 复核 | 在已有 PP2 × TP2、MoE EP4 + TP4 配置注入可控偏差 | 末级损失、非零校正、更新稳定性；MoE 记录路由与随机种子 |
| E. 多轮轨迹 | 至少两轮回答，中间插入工具返回，跨越一个 CP 切分边界 | 每轮首尾生成位置的标签与头部 ID、工具行掩码、覆盖率告警 |

建议先用 FP64 稠密参考定位数学误差，再按实际 FP32/BF16 路径记录最大绝对误差和相对误差。测试前用相同精度的重复基线确定容差并写入记录。对齐索引、掩码和非法 ID 的判定要求精确一致；任何非预期 NaN、Inf、通信超时或整体梯度随 TP/CP 倍增都应先定位。

### 4.2 复核 30B 的四组实验

参照[已有实验图](./sc_30b.png)和[绘图脚本](./plot_30b.py)。核对原始配置后再决定是否需要重跑。

- **固定主损失。** 若开启组使用 `sc_loss_mode=reinforce`，关闭组应设置 `use_score_centering=false`、`sc_reinforce_baseline=true`。开启组保持 `sc_reinforce_baseline=false`。若采用 `ppo_additive`，关闭组保留同一套 PPO 裁剪参数。配置含义见 [cli_args.py 第 1904–1931 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/api/cli_args.py#L1904-L1931)。
- **固定分布与样本。** 两组保持模型、词表归一化、初始 LoRA、数据顺序、采样参数和噪声种子一致。先在一份冻结微批上比较开关差异，再开展在线训练。将无噪声和有噪声分别配对。
- **区分运行状态和统计证据。** PR 报告的是单种子、vLLM 退出前的 207 步和 137 步窗口。保留各组退出原因、有效步数和共同评估窗口。补充稳定性运行与独立种子后再推广效果结论。连续训练步之间存在相关性，逐步配对的 t 值不宜当作跨种子复现证据。

建议每个任务保存一行记录：

```text
提交 | 硬件与软件版本 | DP/TP/CP/PP/EP | dtype | 真实/物理词表宽度 | seed
主损失与 SC 参数 | 有效 token 数 | 最大误差 | 梯度范数比 | 有效步数 | 退出原因 | 日志链接
```

## 五、同步修正教程与 PR 说明

定位：[megatron.md 第 74–79 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/docs/en/tutorial/megatron.md#L74-L79)、[megatron.md 第 100–108 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/docs/en/tutorial/megatron.md#L100-L108)、[megatron.md 第 83–88 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/docs/zh/tutorial/megatron.md#L83-L88)。

1. 说明停止梯度的是残差系数，训练端选中 token 的 log-prob 仍参与反向传播。实现见 [score_centering.py 第 327–349 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/utils/score_centering.py#L327-L349)。
2. 删除“启用前先查看 sc_rho”和固定漂移阈值。[actor.py 第 1044–1078 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/trainer/ppo/actor.py#L1044-L1078) 仅在提供校正项和指标时记录该值。
3. 将 `rollout.vllm.max_logprobs` 改为顶层 `vllm.max_logprobs`，与 [cli_args.py 第 3949–3957 行](https://github.com/areal-project/AReaL/blob/32ea6608f7b39b1468f0fb544394cffb85a78d49/areal/api/cli_args.py#L3949-L3957) 一致。补充 `rollout._version=v1` 以及蒸馏限制。
4. CP 验收前，在 PR 支持矩阵中继续区分“已实现切分和还原”与“已在 Ascend 完成端到端验证”。

**建议替换的中文说明**

> 开启分数中心化后，sc_rho 表示采样端与训练端在同一 top-k 集合之外的概率质量之比。接近 1 只说明两端尾部总质量接近，头部各 token 的概率仍可能不同。建议同时查看 sc_q_mass、sc_p_mass、sc_correction 和 sc_loss_term，并用固定样本检查梯度变化。

可用反例验证：采样头为 `(0.6, 0.3)`，训练头为 `(0.3, 0.6)`，两边尾部均为 0.1。此时 `rho=1`，但在 `sc_mode=none` 下，校正项为 `0.3 × log(0.3/0.6) ≈ -0.208`。因此原冒烟实验中接近 1 的 rho 无法单独证明校正项为零。

## 六、提交前核对

- [ ] TP1 与 TP2 对非法 ID 的处理一致；已核实普通路径的补齐列行为。
- [ ] 教师、critic、MTP、树训练和分块配置均有正反例，关闭 SC 的路径无新增切分。
- [ ] Megatron 测试实际执行，保留 pytest 的跳过原因和真实进程组的结果。
- [ ] Ascend 已完成与尚未完成的组合逐项标注，曲线可追溯到配置、提交与有效窗口。
- [ ] 中英文教程和 PR 说明同步更新，硬件状态仅按已取得的证据填写。
