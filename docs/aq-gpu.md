# 在 aq 下运行 PaddleAPITest

aq 通过 `CUDA_VISIBLE_DEVICES` 分配给任务若干张 GPU；进程内只能使用这些卡。
PaddleAPITest 的 engine 会把这个变量当作**唯一可信的可见列表**，不会再用全机 NVML
数量去枚举/选择卡。

## 规则

1. **不要自己设置 `CUDA_VISIBLE_DEVICES`**。aq 已经设置；手动覆盖会越界。
2. `--gpu_ids` 使用**逻辑 id**：`0..visible-1`，不是物理卡号。
   - aq 分配到 `3,5` 时，`--gpu_ids 0,1` 对应物理 `3,5`。
   - `--gpu_ids -1` 表示所有可见卡。
   - `--num_gpus` 不能超过可见卡数量。
3. 不要用 `nvidia-smi` 自己挑卡；用 `aq status` 看空闲，用 `aq run/submit` 拿卡。
4. `CUDA_VISIBLE_DEVICES` 为空表示没有可见 GPU，engine 会按 CPU/无加速器处理。
5. 只支持整数索引；GPU UUID 形式暂不支持。

## 示例

```bash
# 单卡
aq run -g 1 -- python engineV4.py \
  --api_config 'paddle.add(Tensor([1, 4], "float32"), Tensor([1, 4], "float32"), )' \
  --accuracy True --use_gpu_mode True --num_gpus 1 --gpu_ids 0

# 多卡批量
aq submit -g 4 -- python engineV4.py \
  --api_config_file config/model/accuracy/1M.txt \
  --accuracy True --use_gpu_mode True --num_gpus 4 --gpu_ids 0,1,2,3

# 双卡 accuracy（需要偶数张可见卡）
aq run -g 2 -- python engineV4.py \
  --api_config_file config/model/accuracy/1M.txt \
  --accuracy_dual_gpu True --num_gpus 2 --gpu_ids 0,1
```

## 实现说明

- 新增 `tester/runtime/gpu_visibility.py`：解析 `CUDA_VISIBLE_DEVICES`，做
  logical id → physical id 的映射。
- `get_device_count()` 有 `CUDA_VISIBLE_DEVICES` 时返回可见数量，而不是全机 NVML 数量。
- `validate_gpu_options()` 校验逻辑 id 后映射为物理 id；后续 worker 设置的
  `CUDA_VISIBLE_DEVICES` 始终是 aq 分配集合的子集，不会扩到分配外的卡。
- engineV2/engineV3 使用同一映射；engineV3 的 `--gpus` 也按逻辑 id 解释。

## 排查

- `no accelerator devices were found`：检查 `echo $CUDA_VISIBLE_DEVICES` 是否为空；
  用 `aq status` 确认是否分到卡。
- `invalid logical GPU id`：`--gpu_ids` 写了物理卡号或超出可见数量，改成 `0..N-1`。
- `CUDA_VISIBLE_DEVICES must contain non-negative integer GPU indices`：
  当前实现不支持 UUID，改用 aq 分配或整数索引。
