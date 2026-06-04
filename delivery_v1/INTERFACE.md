# Slot Extractor v1 — Interface Contract

**版本**：v1 (2026-06-03)
**用途**：B/C 同学接入时**唯一需要严格遵守的契约**。其余细节请看 `HANDOFF.md`。

---

## 1. 主类 API

```python
from slot_extractor_delivery_v1.code.inference.infer import SlotEncoder

encoder = SlotEncoder.from_pretrained(
    ckpt_path: str,              # e.g. "ckpts/slot8_d256_v1.pt"
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,   # bf16 推荐；fp32 也支持
)

encoder.eval()                   # 始终 eval mode，内部不带 dropout
for p in encoder.parameters():
    p.requires_grad = False      # frozen 模式，强烈建议
```

**`from_pretrained` 内部完成**：
1. 加载 ckpt 字典 `{"state_dict": ..., "config": dict}`
2. 实例化 `DINOSAURModel(DINOSAURConfig(**config))`
3. `model.load_state_dict(state_dict)`
4. 移动到 device + 指定 dtype
5. 设置 eval mode + frozen parameters

**ckpt 内部 config 字段**（v1 固定值）：

```python
DINOSAURConfig(
    dinov2_path: str,            # 训练时绝对路径；推理时会从此 ckpt 内 config 读
    num_slots: int = 8,
    slot_dim: int = 256,
    num_iterations: int = 3,
    decoder_hidden_dim: int = 512,
    image_size: int = 224,
    patch_grid_size: int = 16,
    slot_mlp_hidden_dim: int = 1024,
)
```

⚠️ 如果接收方的 DINOv2-large 路径跟 ckpt 内记录的不同，请在 `from_pretrained` 时显式覆盖：

```python
encoder = SlotEncoder.from_pretrained(
    ckpt_path,
    dinov2_override="/path/to/your/dinov2-large",
)
```

---

## 2. 输入契约

```python
image: torch.Tensor
  shape:  (B, 3, 224, 224)
  dtype:  float32 / float16 / bfloat16
  device: 同 encoder
  range:  ImageNet-normalized
          mean = (0.485, 0.456, 0.406)
          std  = (0.229, 0.224, 0.225)
```

**预处理工具**（处理 PIL Image 或 numpy uint8 array）：

```python
from slot_extractor_delivery_v1.code.inference.preprocess import preprocess_for_dinov2

image_tensor = preprocess_for_dinov2(
    pil_or_numpy_image,
    target_size: int = 224,
    resize_algorithm: str = "INTER_AREA",    # 缩小用 INTER_AREA，放大用 BILINEAR
)
# 返回 (3, 224, 224) float32 ImageNet-normalized tensor
```

**输入断言**（推荐在调用前 assert）：

```python
assert image.shape[1:] == (3, 224, 224), f"got {image.shape}"
assert image.dtype in (torch.float32, torch.float16, torch.bfloat16)
```

---

## 3. 输出契约

```python
output: dict[str, torch.Tensor] = encoder(image)
```

| Key | Shape | Dtype | 语义 | 给谁用 |
|---|---|---|---|---|
| `"slots"` | (B, 8, 256) | 同输入 dtype | **主输出**——8 个 object-centric slot tokens | ⭐ 喂给 UniT vision branch |
| `"slot_attn"` | (B, 8, 256) | 同输入 dtype | Encoder attention：patch (256) → slot (8) 的软分配 | ⭐ Viz / debug |
| `"attn"` | (B, 8, 256) | 同输入 dtype | Decoder alpha：重建时每个 slot 的"覆盖区域" | viz 备用 |
| `"target"` | (B, 256, 1024) | float32 | Frozen DINOv2 patch features（如果你也想用原 patch）| ablation / aux loss |
| `"recon"` | (B, 256, 1024) | float32 | DINOSAUR 重建的 patch features | aux loss / debug |
| `"loss"` | () scalar | float32 | DINOSAUR reconstruction MSE | aux loss / joint train |

**重要的语义区别**：

- `slot_attn`（**encoder side**）：每个 patch 在 8 个 slot 上的软分配权重——**这才是 "slot mask" 的标准 viz**
- `attn`（**decoder side**）：每个 slot 在 256 个输出 patch 上的覆盖权重——是"重建时谁负责哪块"
- **Viz 必须用 `slot_attn`，不要用 `attn`**

`slot_attn` 在第 8 维（slot 维）上 softmax，即 `slot_attn.sum(dim=1) == 1` 在每个 (b, n) 位置成立（向 slot 维归一化）。

---

## 4. 张量形状速查表

| 阶段 | 形状 |
|---|---|
| 输入 image | (B, 3, 224, 224) |
| DINOv2 patch features (内部) | (B, 256, 1024) |
| Linear input_proj (内部) | (B, 256, 256) |
| Slot Attention 输出 = `slots` | (B, 8, 256) |
| Broadcast decoder 输出 = `recon` | (B, 256, 1024) |

**关键尺寸常量**（在 ckpt 内是 frozen 的，不能在推理时改）：

- `K = num_slots = 8`
- `slot_dim = 256`
- `patch_grid = 16 × 16 = 256`
- `dinov2_hidden = 1024`

---

## 5. 跨帧匹配工具

```python
from slot_extractor_delivery_v1.code.inference.temporal_match import hungarian_match_slots

slots_t = encoder(image_t)["slots"]                # (B, 8, 256)
slots_tk = encoder(image_tk)["slots"]              # (B, 8, 256)

slots_tk_matched = hungarian_match_slots(
    reference=slots_t,          # 作为锚定
    query=slots_tk,             # 被重排
    metric: str = "cosine",     # 或 "euclidean"
)
# 返回 (B, 8, 256)，slots_tk_matched[:, i] 与 slots_t[:, i] 在表征空间最近
```

**说明**：
- 内部按 batch element 独立做 Hungarian assignment（`scipy.optimize.linear_sum_assignment`）
- 对 (B, 8, 256) 整体调用一次，shape 不变
- 用于 UniT fusion 看两帧 slot 时保证 index 对应
- **不会改变 slot 内容，只改变 index 顺序**

---

## 6. NPZ 预计算格式（precomputed_slots/）

A 同学在自己训练数据上预先 dump 了 slot 输出，存在 `precomputed_slots/slots_train_set.npz`。**仅供参考**，B/C 同学的 task 集和 episode 不一定一样，可以拿来做 schema 模仿。

```python
import numpy as np
data = np.load("precomputed_slots/slots_train_set.npz", allow_pickle=False)

data["paths"]        # (N,) str array, 帧的绝对路径
data["domains"]      # (N,) str, 取值 {"robot", "human"}
data["tasks"]        # (N,) str
data["episode_ids"]  # (N,) int32
data["frame_idxs"]   # (N,) int32
data["phases"]       # (N,) str, v1 全部 "unknown"
data["slots"]        # (N, 8, 256) float32
data["slot_attn"]    # (N, 8, 256) float32
```

NPZ schema 是 **versioned**——字段名 / shape / dtype 都不会在 v1.x 内改动。v2 如有变化会在文件名标 `_v2` 后缀。

---

## 7. 依赖（最小集）

`code/requirements.txt`：

```
torch>=2.0
transformers>=4.40            # 加载 DINOv2
pillow>=9.0
scipy>=1.10                   # Hungarian matching
numpy>=1.24,<2.0              # ⚠️ 上限是因为 gr00t / robocasa 还没适配 numpy 2.x
```

**不依赖**：opencv（如果你用 PIL）、h5py、torchvision（preprocess 用 PIL 实现）、wandb、tensorboard。

⚠️ **不要 `pip install`**——会跟 UniT 的环境冲突。直接把 `code/` 加入 `PYTHONPATH`：

```bash
export PYTHONPATH="/path/to/slot_extractor_delivery_v1/code:$PYTHONPATH"
```

或 sys.path.insert 即用即走。

---

## 8. 错误处理 / 边界情况

| 输入 | 行为 |
|---|---|
| image 不是 (B, 3, 224, 224) | `AssertionError`（在 forward 入口）|
| image 不在 GPU 但 encoder 在 GPU | 自动 .to(device)（但有性能 warning） |
| Batch size = 0 | 返回所有输出 batch 维 = 0 的空 tensor |
| Image normalization 错（如 [0,255] 而非 [-1,2] 范围）| **不会报错**——但 DINOv2 出来的 patch features 失真，slot 质量崩 |
| dinov2_path 不存在 | `FileNotFoundError`，明确报错 |
| ckpt 是 v1 但 code 是 v2（schema 不匹配）| 显式 raise，提示版本不匹配 |

⚠️ **没有自动 ImageNet 归一化检查**——B/C 同学务必用 `preprocess.preprocess_for_dinov2` 或自己确保 normalization 正确。

---

## 9. 版本兼容性

| 改动类型 | 版本号变化 | 接口契约 |
|---|---|---|
| Bug fix / 性能优化 | v1.0 → v1.1 | 输入输出 schema **不变** |
| Slot_dim / K 改变 | v1.x → v2.0 | NPZ schema 变化，会有迁移文档 |
| 加 v2 跨帧训练 ckpt | v1.x → v2.0 | 推理 API 不变；ckpt 内 config 加 `pair_gap_frames` 字段 |
| Hungarian matching 算法换 | v1.x → v1.x | 函数签名不变 |

---

## 10. 一句话 cheat sheet

```python
encoder = SlotEncoder.from_pretrained("ckpts/slot8_d256_v1.pt").eval()
slots = encoder(image_normalized_224)["slots"]   # (B, 8, 256) — feed UniT vision branch (after Linear 256→1024)
```
