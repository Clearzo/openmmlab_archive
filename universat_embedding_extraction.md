# UniverSat 在 PASTIS-R 上抽取 embeddings 的代码与配置说明

已完成 UniverSat 在 PASTIS-R 上抽取 embeddings 的代码与配置。所有改动都在 `universat_run/openmmlab_archive/mmseg/projects/universat/` 目录下，未修改 MMSegmentation 源码，也符合“自定义 project 在 mmseg 源码外运行”的要求。

---

## 一、新增文件清单

| 文件 | 说明 |
|------|------|
| `universat_run/openmmlab_archive/mmseg/projects/universat/tools/extract_embeddings.py` | 主抽取脚本，参考并适配了 `olmoearth/tools/extract_embeddings.py` |
| `universat_run/openmmlab_archive/mmseg/projects/universat/tools/common.py` | 从 `olmoearth/tools/common.py` 同步的辅助函数（GeoTIFF/JSON/进度条/仿射变换） |
| `universat_run/openmmlab_archive/mmseg/projects/universat/tools/extract_embeddings_pastisr.sh` | 单卡启动示例脚本 |
| `universat_run/openmmlab_archive/mmseg/projects/universat/tools/README.md` | 使用说明 |
| `universat_run/openmmlab_archive/mmseg/projects/universat/configs/extract_embeddings_pastisr_universat-base.py` | PASTIS-R 抽 embedding 专用配置 |

---

## 二、`olmoearth/tools/extract_embeddings.py` 的原理

原脚本核心流程：

1. **解析命令行参数**，加载 MMSeg config（`Config.fromfile`），注册 custom_imports。
2. **按 split 遍历**：
   - 从 `cfg.{train,val,test}_dataloader.dataset` 构建 `DATASETS.build(...)`；
   - 从 `cfg.model.backbone` 构建 backbone 并 `init_weights()`；
   - 对 `dataset[index]` 逐个样本前向，得到 backbone 输出的 feature map；
   - 把 embedding、label、可选的 input/raw_input 写成 GeoTIFF；
   - 每个 split 生成一个 `manifest.json`。
3. **分布式**：按 `RANK/WORLD_SIZE` 切分样本，rank 0 合并各 rank 的 manifest。
4. **tiling**：当样本大于 `tile_size` 时，用滑动窗口切 patch、各自过 backbone、最后用 weighted overlap blend 拼回整图。
5. **复用**：`--skip-existing` 会检查已存在的 `embedding.tif` 与 `label.tif`，存在则只写 manifest。

---

## 三、针对 UniverSat/PASTIS-R 的关键适配

### 3.1 输入结构不同：从单张 tensor 变为 modality dict

- OlmoEarth 的 `inputs` 是一张 `(C,H,W)` 或 `(B,C,H,W)` 的张量。
- UniverSat PASTIS-R 的 `inputs` 是 dict：`{s2, s1, s2_dates, s1_dates}`，其中 modality 是 `(T,C,H,W)`，dates 是 `(T,)` 的 long 张量。

因此做了以下修改：

- **`_stack_inputs`**：改为对 dict 中的每个 key 分别 stack； modality 转 float，dates 保持 long。
- **`_get_first_modality`**：从 dict 中找一个非日期 key，用于判断空间形状。
- **bucket key**：原来用单张 tensor 的 shape，现在用所有 input key 的 shape 元组，避免不同时间长度混批。

### 3.2 Backbone 输出 stride 的推导

OlmoEarth 直接用 `cfg.model.backbone.patch_size` 作为 feature_stride。UniverSat 的 `output_grid` 配置的是输出 token 网格的边长（例如 128 表示 128×128 输出），而输入空间尺寸会变化，因此 stride = `input_size // output_grid`。

- 新增 `_get_output_grid(cfg)` 读取 `model.backbone.output_grid`；
- 在 `_extract_tiled_feature` 内部根据当前样本的 `(H, W)` 和 `output_grid` 计算 `feature_stride`；
- PASTIS-R 原生 128×128，output_grid=128，stride=1，因此默认关闭 tiling（`tile_size=0`）。

### 3.3 不支持 raw input 导出

OlmoEarth 的 pipeline 会额外保留原始未归一化图像。PASTIS-R 的 `PackUniverSatPASTISInputs` 没有这种机制，因此：

- 默认 `--save-raw-inputs=False`；
- `_save_task_output` 中遇到 `save_raw_inputs=True` 直接抛 `NotImplementedError`；
- `main()` 里 also 加了前置校验，遇到 `--save-raw-inputs` 会友好报错。

### 3.4 `--save-inputs` 的行为调整

由于输入是时间序列 dict，GeoTIFF 无法保存 4D 数据，所以对每个 modality 做时间轴平均，保存为 `input_<modality>.tif`。manifest 中记录 `input_paths` 和 `input_shapes`（dict 形式）。

### 3.5 样本 ID 与 georef

- `_safe_sample_id` 优先使用 PASTIS-R 的 `id_patch`；
- PASTIS-R 没有 CRS/仿射变换，georef 相关函数返回 None，GeoTIFF 使用 `Affine.identity()`。

### 3.6 配置文件

新配置 `extract_embeddings_pastisr_universat-base.py`：

- 复用 `UniverSatPASTISDataset` 和 `PackUniverSatPASTISInputs`；
- `temporal_dropout=0`、`test_mode=True`，保证推理时不随机 drop 时间步；
- 只保留 backbone 相关配置，`decode_head=None`（训练不可用，仅用于抽取）；
- 与现有训练配置保持一致的环境变量 `MM_ARCHIVE_DATA_HOME`、`MM_ARCHIVE_CKPT_HOME`。

---

## 四、运行方式

在 MMSegmentation 根目录（包含 `tools/` 的目录）执行：

```bash
export PYTHONPATH=".:$PWD/projects/universat:$PWD/projects/universat/pastis:$PYTHONPATH"
export MM_ARCHIVE_DATA_HOME=/path/to/data
export MM_ARCHIVE_CKPT_HOME=/path/to/checkpoints

python projects/universat/tools/extract_embeddings.py \
    projects/universat/configs/extract_embeddings_pastisr_universat-base.py \
    --output-root work_dirs/universat_pastisr_embeddings \
    --splits train val test \
    --batch-size 1 \
    --tile-size 0 \
    --device auto \
    --precision bf16
```

或使用提供的脚本：

```bash
bash projects/universat/tools/extract_embeddings_pastisr.sh
```

分布式：

```bash
torchrun --nproc_per_node=2 projects/universat/tools/extract_embeddings.py \
    projects/universat/configs/extract_embeddings_pastisr_universat-base.py \
    --output-root work_dirs/universat_pastisr_embeddings \
    --splits train val test
```

---

## 五、输出结构示例

```text
work_dirs/universat_pastisr_embeddings/
  train/
    12345/
      embedding.tif
      label.tif
      input_s2.tif      # 仅当 --save-inputs
      input_s1.tif
  train.json
  val.json
  test.json
  summary.json
```

---

## 六、已做的基础检查

- 对 `extract_embeddings.py`、`common.py`、`extract_embeddings_pastisr_universat-base.py` 执行了 `python -m py_compile`，均通过。
- 清理了生成的 `__pycache__`。
- 已把 `extract_embeddings_pastisr.sh` 设为可执行。

---

## 七、需要你在有 MMSeg 环境的机器上调试并反馈的点

1. **导入路径**：确认 `PYTHONPATH` 包含 mmseg 根目录、`projects/universat`、`projects/universat/pastis` 后，`Config.fromfile` 能正确解析配置并导入 `projects.universat.universat` 与 `universat_pastis`。
2. **Backbone 前向**：确认 `backbone(inputs)[0]` 返回 `(B, C, 128, 128)`（PASTIS-R 128×128 输入）。
3. **日期 tensor 类型**：确认 `s2_dates`、`s1_dates` 在前向过程中保持 `long`，不会被转成 float。
4. **`output_grid` 语义**：如果实际运行时 backbone 输出不是 128×128，请反馈真实输出形状，可能需要调整 `_get_output_grid` 或 tiling 逻辑。
5. **显存/批次**：默认 `batch-size=1` 是为了避免 PASTIS-R 各样本时间长度不一致导致 stack 失败；如果显存允许且时间长度一致，可尝试加大。
6. **标签维度**：`data_sample.gt_sem_seg.data` 预期是 `(1, H, W)`，squeeze 后 `(H, W)`；如维度不一致请反馈。
7. **`--save-inputs` 的语义**：当前保存的是时间轴平均；如需保留完整时间序列，需改为其它格式（如每个 timestep 一张 GeoTIFF）。

请把报错信息贴回来，我再继续针对性修复。
