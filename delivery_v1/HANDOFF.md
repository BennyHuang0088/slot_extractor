# Slot Extractor v1 → UniT Integration Handoff

**版本**：v1 (2026-06-03 起草，Day 3 训练前)
**交付方**：A 同学（DINOSAUR-style slot extractor 路线）
**接收方**：B/C 同学（接入 UniT visual branch + tokenizer 重训）
**配套阅读**：
- `INTERFACE.md` — 模块 API 与张量契约（最小契约文档）
- `examples/04_integration_with_unit_vision_branch.py` — 接入伪代码
- `UniT_docs/slot_extractor_workplan.md` — A 同学侧完整工作文档
- `UniT_docs/progress_report.md` — UniT 架构事实核查（F1-F8）

---

## 0. TL;DR（30 秒读完）

本交付包提供一个**冻结的 slot extractor 模块**，把任意 224×224 图像编码为 **8 个 256 维 object-centric slot tokens**。整条 DINOSAUR-style pipeline 完整：DINOv2-large(frozen, layer -2) → Slot Attention (K=8, dim=256, 3 iters) → Broadcast Decoder（仅训练用，推理可丢）。

**B/C 同学接入 UniT 时**：

1. 把 `SlotEncoder` 当 frozen 模块插在 UniT vision branch 的 DINOv2 之后
2. 加 `Linear(256→1024)` 投影匹配 UniT M-Former 接口（**仅匹配 shape，不补容量**）
3. 删除 Vision Branch M-Former 的 patch position embedding
4. **下游 Vision M-Former / Fusion / RVQ / Vision Decoder / Action Decoder 全部从零重训**——不能 fine-tune 老 ckpt

**预期收益**：跨本体（human/robot）表征对齐改善；tokenizer 训练显存因序列长度 256→8 而下降一个数量级。

**预期代价**：vision_recon_loss / action_recon_loss 比原版略差（信息瓶颈 8192→2048 维，4× 更紧）；RVQ codebook 前 ~10k 步不稳。

---

## 1. 这是什么 / 为什么存在

### 路线背景

UniT 原版视觉分支是 patch-level：DINOv2 输出 256 个 patch token，经 Vision Branch M-Former 压成 8 个 query token 后送 Fusion。我们假设 **patch token 的颗粒度天然带 embodiment-specific appearance bias**（人手皮肤纹理 vs 机器人金属反光在 patch 上差异巨大），导致跨本体对齐困难。

DINOSAUR-style slot extractor 把 256 个 patch 通过无监督 Slot Attention 聚合为 8 个 **object-centric slot tokens**——希望用语义对象代替像素邻域作为视觉基本单位。

详细动机与决策过程：[`UniT_docs/slot_extractor_workplan.md §0-§1`](../../UniT_docs/slot_extractor_workplan.md)。

### A 同学已做的事

- 抽取训练集：9,784 帧（6,784 EgoDex `basic_pick_place` human + 3,000 RoboCasa GR1 PnP 3 task robot），存在 `slots_extractor/data/`
- 训练 DINOSAUR-style slot extractor，输出 `ckpts/slot8_d256_v1.pt`
- 验证 slot 质量（Day 4 viz）：see `eval_results/slot_quality_report.md`
- 评估跨本体对齐（retrieval / similarity / t-SNE）：see `eval_results/`

### B/C 同学要做的事（本文档主要服务的人）

1. 把 `SlotEncoder` 接入 UniT `gr00t_n1_tokenizer_unit.py` 视觉分支入口
2. 重训 tokenizer（vision M-Former + RVQ + decoders）
3. 复测 cross-embodiment 对齐在 fused token 层是否仍然保持（**slot 层面对齐 ≠ fused token 层面对齐**，要单独验证）

---

## 2. 文件夹结构

```
slot_extractor_delivery_v1/
├── README.md                                # 5 分钟上手
├── HANDOFF.md                               # 本文件
├── INTERFACE.md                             # 模块 API + 张量契约
│
├── ckpts/
│   ├── slot8_d256_v1.pt                     # 模型权重 + config（torch.save dict）
│   └── slot8_d256_v1.json                   # config 备份（防 pickle 兼容问题）
│
├── code/                                    # 仅推理需要的代码（精简版，无训练循环）
│   ├── models/
│   │   ├── slot_attention.py                # lucidrains 版（含 license header）
│   │   ├── dino_backbone.py                 # frozen DINOv2 wrapper
│   │   ├── decoder.py                       # broadcast decoder（推理可不调）
│   │   └── dinosaur.py                      # 整体 pipeline
│   ├── inference/
│   │   ├── infer.py                         # ⭐ SlotEncoder 类（同学 import 这个）
│   │   ├── temporal_match.py                # Hungarian 跨帧 slot 匹配
│   │   └── preprocess.py                    # 224×224 + ImageNet normalize
│   ├── requirements.txt                     # torch / transformers / pillow / scipy
│   └── __init__.py
│
├── examples/
│   ├── 01_encode_single_image.py
│   ├── 02_batch_encode_to_npz.py
│   ├── 03_temporal_matching_demo.py
│   └── 04_integration_with_unit_vision_branch.py   # ⭐⭐ 必看
│
├── viz_samples/                             # 100+ 张 slot attention overlay sanity check
│   ├── robot/
│   ├── human/
│   └── README.md
│
├── eval_results/
│   ├── tsne_patch_vs_slot.png
│   ├── retrieval_summary.json
│   ├── temporal_stability_report.md         # 跨帧 cosine sim 统计
│   └── slot_quality_report.md
│
└── precomputed_slots/                       # 可选：A 同学训练帧的 slot dump
    ├── slots_train_set.npz                  # (N=9784, 8, 256) + metadata
    └── README.md
```

---

## 3. 接入 UniT：必须改 / 必须重训 / 可保持

### 3.1 必须改（接口层面）

| UniT 现状 | 改成 | 原因 |
|---|---|---|
| Vision Branch M-Former 输入：(B, 256, 1024) patch tokens | (B, 8, 1024) slot tokens（经投影）| Slot Attention 输出 8 个 256d slot，加 `nn.Linear(256, 1024)` 匹配接口 |
| Vision Branch M-Former 内 patch position embedding（learnable 256×D）| **删除**或换成 8 个 slot-index embedding | Slot 是 permutation invariant 的集合，patch 位置嵌入语义错 |
| Loss 函数：`vision_recon + action_recon + vq_commitment` | （可选）+ `dinosaur_recon`（slot 重建 DINO 特征）| 仅当决定 joint train slot extractor 时；frozen 模式下不需要 |

### 3.2 必须重训（不能加载老 ckpt）

| 组件 | 为什么 | 老权重能 init 吗 |
|---|---|---|
| Vision Branch M-Former | 输入序列 256→8，hidden 1024→256→1024，PE 语义变化 | ❌ 完全不能 |
| RVQ codebook (2 stages × 128 × 32d) | 入参分布完全变 | ❌ code restart 会救一些，但前 10k 步会乱 |
| Vision Decoder (12 层 ViT) | 入参变化，重建目标不变 | ❌ |
| Action Decoder | tokenizer 输出语义变了 | ❌ |
| Fusion M-Former + 3 路 align_* | 视觉条件分布变 | ❌ |

### 3.3 可保持冻结

- DINOv2-large backbone（本来就 frozen）
- **Slot Extractor 本身（强烈建议 v1 frozen）**
- Action Encoder（动作分支没动）
- VLA 主模型（Qwen2.5-VL + bridge tokens）——本路线只动 tokenizer，不动 VLA backbone

### 3.4 Frozen vs Joint Train 决策

| 模式 | 优点 | 缺点 | 推荐 |
|---|---|---|---|
| **Frozen slot extractor**（v1）| 接入简单；slot 保持 object-centric 性质 | Slot 不适应 UniT 任务，表征容量可能浪费 | ⭐⭐ 第一版默认 |
| Joint train + DINOSAUR aux loss（v2）| Slot 适应下游需求 | 调 aux loss 权重难；slot 可能 drift 成非 object-centric；多一倍可训参数 | 仅当 v1 vision_recon 比原版差很多时上 |

**Joint train 起点超参**：

- DINOSAUR aux loss 权重 `λ_dinosaur = 0.1`（vision_recon=1.0 为参考）
- Slot extractor lr = 1e-5（vs 主网 1e-4），用更小 lr 避免 slot 表征塌掉
- 监控 `slot_attn` 的 patch entropy；< 0.5 立刻拉 lr 或加 entropy reg

---

## 4. 已知坑 / 7 个必须知道

按你大概率撞到的顺序排：

### #1 Slot 维度 256 vs UniT M-Former hidden 1024 不匹配

**第一个会看到的硬错误**。`SlotEncoder.forward(image)["slots"]` 出来是 (B, 8, **256**)。UniT Vision Branch M-Former 期望 1024d 输入。

**修法**：加 `nn.Linear(256, 1024)` 投影。**⚠️ 这只匹配 shape，不补容量**——投影后矩阵秩仍然 ≤ 256，1024d 输出空间只有 256d 真实秩。下游 M-Former 在 1024d 内只能用到 1/4 容量。

**这是 slot_dim 设计选择带来的固有信息瓶颈**：8 × 1024 = 8192 维 vs 8 × 256 = 2048 维，4× 收紧。若要真正恢复容量必须重训 slot extractor（slot_dim 提到 512 或 1024，K 不变）。**v1 接受这个瓶颈**，看下游表现再说。

### #2 Patch Position Embedding 不能复用

UniT Vision Branch M-Former 几乎肯定有 `nn.Parameter(1, 256, hidden)` 的 PE。直接砍前 8 行会让"前 8 个 patch 位置"被错误地映射为"8 个 slot 身份"。

**修法（任选其一）**：
- 最简：设个 `use_position_embedding=False` flag，conditional skip
- 替换：`nn.Parameter(1, 8, hidden)` 做 learnable slot-index embedding（但破坏了 slot permutation invariance）
- **我推荐**：直接删 PE，让 M-Former 当 set encoder 用

### #3 Slot 是集合，跨帧索引会跳

DINOSAUR 训练目标 per-frame，slot index 在不同 forward 间是**任意**的——同一物体在 t 帧可能是 slot 3、在 t+k 帧可能跳到 slot 5。

**对 UniT 的具体冲击**：UniT 吃 `(o_t, o_{t+k}, a_{t:t+k})` 两帧。slot index 跳动会让 fusion 学不到稳定 visual ↔ action 对应。

**缓解办法**（按代价升序）：

1. **推理时 Hungarian matching**（`code/inference/temporal_match.py` 已提供）：把 `slots_{t+k}` 按和 `slots_t` 的 cosine sim 最大化重排。零训练成本。
2. **帧对训练 + consistency loss**（slot extractor v2，未交付）：见 `UniT_docs/slot_extractor_workplan.md §4.6`，~95 行改动。
3. **SAVi-style recurrent slot binding**：架构改动大，需要视频 dataset。第三版才考虑。

**当前 v1 状态**：`eval_results/temporal_stability_report.md` 报告了平均 cosine sim：
- ≥ 0.7：稳定，方案 1 够用
- 0.4 – 0.7：可用但有抖动，建议方案 1 + 监控下游
- < 0.4：严重抖，跑方案 2 升级 slot extractor

### #4 信息瓶颈变窄 → 重建质量必然下降

进 RVQ 之前的 fused feature 容量从 8192 维降到 2048 维，4× 更紧。预期影响：

- `vision_recon_loss`（cosine sim 距离）比原版差 2-5%
- `action_recon_loss` 略升
- 整体 manipulation 成功率（端到端 SR）可能下降几个点

**诊断**：跑完 tokenizer 重训后，先看 vision/action recon loss 是否接近原版（progress_report 你已知 baseline 数字）。

**缓解**：若退化严重，**唯一真正补容量的办法是重训 slot extractor，slot_dim 提到 512 或 1024**。投影层换不了容量。

### #5 RVQ codebook 前 ~10k 步不稳

新输入分布下，老 codebook entries 全部失效。UniT 自带 dead-code restart 会救一部分，但前 ~10k 步 loss 会抖。

**这是正常的，不要 10k 步就停**。建议盯 `vq_loss` 是否在 20k 步左右开始平稳；如果到 50k 步还在剧烈震荡，那是配置问题不是 codebook 训练问题。

### #6 Fusion 的 3 路 routing 兼容性

UniT fusion 有 `(visual-only / action-only / both)` 三条 path，由 (pv, pa) presence flag 路由（progress_report F1）。slot 替换不破坏 routing 机制本身（路由是数据驱动）。但：

- `visual-only` 路径现在解码的是 **8 slot → action**——比原版 (8 query token from M-Former) 任务更难，因为 slot 信息密度低
- `action-only` 路径不变
- `both` 路径需要 slot + action 对齐

**预期**：visual-only 路径性能下降最明显，是端到端 SR 退化的主要来源。若要保 visual-only 性能，slot 端可能要加更多容量（slot_dim ↑ 或 K ↑）。

### #7 Cross-embodiment 对齐**不是自动传递**到下游

整条路线核心 claim 是"slot 层对齐 → fused token 层对齐 → cross-embodiment generalization"。**但前两个箭头都不自动**。

会发生的失败模式：slot extractor 出来人/机两侧 slot 分布相似（A 同学已在 eval_results 验证），但下游 M-Former + Fusion 可能仍学到 domain-specific 特征（action / state 信号可以 leak embodiment 信息）。

**B/C 同学接入完成后必须做的验证**：

1. 拿训好的 tokenizer，跑同样的 cross-embodiment retrieval 评估，但在 **fused token 层**（不是 slot 层）
2. 看 t-SNE 上 human/robot fused token 是否仍混合
3. 看 codebook 使用直方图 human vs robot 的 KL 散度是否 < 原版

如果 fused token 层对齐没保住，说明 slot 这层的对齐被下游 retrain 抹掉了——需要在下游加 cross-embodiment regularization（contrastive loss 之类）。

---

## 5. 接入示例（伪代码）

完整可运行版见 `examples/04_integration_with_unit_vision_branch.py`。核心思路：

```python
# 在 UniT/gr00t/model/tokenizer/gr00t_n1_tokenizer_unit.py 的视觉分支入口插入

from slot_extractor_delivery_v1.code.inference.infer import SlotEncoder

class UniTVisionBranchWithSlots(nn.Module):
    def __init__(self, slot_ckpt_path, unit_hidden_size=1024):
        super().__init__()
        # 加载 frozen slot extractor
        self.slot_encoder = SlotEncoder.from_pretrained(slot_ckpt_path)
        self.slot_encoder.eval()
        for p in self.slot_encoder.parameters():
            p.requires_grad = False
        
        # 256 → 1024 接口投影（⚠️ 容量瓶颈仍是 256）
        self.dim_proj = nn.Linear(256, unit_hidden_size)
        
        # 原 UniT VisionBranchEncoder，但要改：
        # - num_patches: 256 → 8（影响 internal seq len）
        # - 删 self.position_embedding
        # - 其余 M-Former 结构不变，从零训
        self.m_former = UniTVisionBranchEncoder(
            num_input_tokens=8,
            hidden_size=unit_hidden_size,
            num_layers=4,           # 原配
            use_position_embedding=False,  # ⭐ 新加 flag
        )
    
    def forward(self, image):
        with torch.no_grad():
            slot_out = self.slot_encoder(image)
        slots = slot_out["slots"]                  # (B, 8, 256)
        slots_projected = self.dim_proj(slots)     # (B, 8, 1024)
        query_tokens = self.m_former(slots_projected)  # (B, 8, 1024)
        return query_tokens
```

**关于跨帧匹配**：如果你的 UniT 训练 dataloader 已经 sample 两帧 `(o_t, o_{t+k})`，可以在 vision branch forward 完之后用：

```python
from slot_extractor_delivery_v1.code.inference.temporal_match import hungarian_match_slots

slots_t = slot_encoder(o_t)["slots"]              # (B, 8, 256)
slots_tk = slot_encoder(o_tk)["slots"]            # (B, 8, 256)
slots_tk_matched = hungarian_match_slots(slots_t, slots_tk)  # (B, 8, 256), 已按 t 重排
```

这样 fusion 看到的两帧 slot 在 index 上对齐。

---

## 6. 预期资源开销

| 项 | 原 UniT tokenizer | 接入 slot 后 | 备注 |
|---|---|---|---|
| Vision M-Former 序列长度 | 264 (256 patch + 8 query) | **16** (8 slot + 8 query) | 自注意力 cost 降 ~175× |
| Tokenizer 训练显存 / 卡 | 120+ GB（progress_report 数字）| **预计 30-50 GB** | 2×H100 80GB 应可训，bs 可能要砍半 |
| Tokenizer 训练步数 | 80k | 估计 40-80k | 输入序列短收敛快，但 RVQ codebook 要重建 |
| Slot extractor 推理开销 | — | DINOv2-large forward + 3 iter SA + decoder | bf16 + bs 32 下约 80ms/batch on H100 |
| 端到端 SR | 66.4%（GR1-full ckpt 实测）| 估计 60-65%（容量瓶颈代价）| 实测前不要 commit 具体数字 |

---

## 7. 已知 v1 局限 / v2 升级路径

| 局限 | 影响 | v2 解决方案 |
|---|---|---|
| Slot_dim=256 导致 4× 容量瓶颈 | vision_recon 下降，端到端 SR 可能掉几个点 | 重训 slot extractor，slot_dim → 512/1024 |
| Slot 跨帧 index 不稳 | fusion 学跨帧关系困难 | 帧对训练 + consistency loss（~95 行改动，dataset 0 成本）|
| Phase 标签全部 `unknown` | 评估指标只能做到 task-level retrieval | Day 4-5 backlog：从 sim state / hand pose 自动推 phase |
| 训练数据只 9.8k 帧、3 个 robot task | slot 可能 overfit 到这几类物体 | 扩 task / 扩 episode；EgoDex 还有 27k episode 可用 |
| 仅 single-frame DINOSAUR | 时序信息丢失 | SAVi-style 视频级 slot binding |

---

## 8. 如何回退（如果 v1 不 work）

按代价升序：

1. **接入失败 / shape 错**：参考 `examples/04_integration_with_unit_vision_branch.py`，检查 `dim_proj` 和 `use_position_embedding=False`
2. **训练发散**：先验证单独的 SlotEncoder forward 正常（跑 `examples/01_encode_single_image.py`）；再用 ckpt 在 A 同学的数据集上复现 `eval_results/` 的数字
3. **下游 SR 退化大**：先 frozen slot 跑 baseline；如果差很多，切 joint train 模式（§3.4）；如果还差，回退到原版 patch 输入做 ablation 对照
4. **整条路线证伪**：A 同学保留 SAM-mask-pool 备选方案（见 `UniT_docs/plan.md §一`），半天可切换

---

## 9. 版本历史

| 版本 | 日期 | 改动 |
|---|---|---|
| v1.0 (draft) | 2026-06-03 | 初版交付（Day 3 训练前的接口契约草稿）|
| v1.0 | TBD | Day 3-6 完成后正式版（含 ckpt + eval_results + viz_samples） |

---

## 10. 联系 / 反馈

- A 同学：负责 slot extractor 本身、v2 升级、数据扩充
- B 同学：object-centric token 模块（可能与 slot extractor 融合）
- C 同学：UniT 集成 + tokenizer 重训 + ablation

接入过程中发现的问题、性能数据、需要的额外 ablation，建议直接 issue 到本目录 `ISSUES.md`（待建），A 同学每日 sync 一次。

如果你撞到本文档 §4 没列的坑，**优先告诉 A 同学**——大概率是 v1 设计漏洞，要进 v2。
