# CUDA-PointPillars 核心概念与专业术语

## 目录

- [一、点云与3D检测基础](#一点云与3d检测基础)
- [二、PointPillars 算法](#二pointpillars-算法)
- [三、CUDA 并行计算](#三cuda-并行计算)
- [四、TensorRT 推理引擎](#四tensorrt-推理引擎)
- [五、目标检测通用概念](#五目标检测通用概念)
- [六、KITTI 数据集](#六kitti-数据集)
- [七、构建与工程](#七构建与工程)

---

## 一、点云与3D检测基础

### 1.1 点云 (Point Cloud)

| 项目 | 说明 |
|------|------|
| **定义** | 由激光雷达传感器采集的三维空间点集合，每个点包含 (x, y, z) 坐标和反射强度 (intensity) |
| **代码实现** | `float* points` 数组，每 4 个 float 为一个点：`(x, y, z, intensity)` |
| **使用示例** | `main.cpp:169` — 从 `.bin` 文件读取点云数据 |
| **相关概念** | [[体素]], [[Pillar]], [[BEV]], [[KITTI]] |

### 1.2 体素 (Voxel)

| 项目 | 说明 |
|------|------|
| **定义** | Volume Pixel 的缩写，将三维空间划分为等大小立方体网格，每个网格为一个体素。本项目只在 Z 轴方向使用单个体素层（高度范围 [-3, 1]），退化为二维的 Pillar |
| **代码实现** | `params.h:29-31` — 体素范围为 x∈[0, 69.12], y∈[-39.68, 39.68], z∈[-3, 1] |
| **使用示例** | `preprocess_kernels.cu:37` — `voxel_idx = floor((point.x - min_x_range) / pillar_x_size)` |
| **相关概念** | [[点云]], [[Pillar]], [[BEV]], [[体素化]] |

### 1.3 Pillar (柱体)

| 项目 | 说明 |
|------|------|
| **定义** | PointPillars 算法的核心数据结构。将三维空间沿 X-Y 平面划分为等大柱体（忽略 Z 轴高度分割），每个柱体称为一个 Pillar。尺寸为 0.16m × 0.16m，覆盖范围 X: [0, 432), Y: [0, 496)，共 432×496 个 Pillar |
| **代码实现** | `params.h:32-35` — `pillar_x_size=0.16, pillar_y_size=0.16, pillar_z_size=4.0` |
| **使用示例** | `params.h:63-65` — `grid_x_size=(69.12-0)/0.16=432, grid_y_size=(79.36)/0.16=496` |
| **相关概念** | [[体素]], [[BEV]], [[MAX_VOXELS]] |

### 1.4 BEV (Bird's Eye View / 鸟瞰图)

| 项目 | 说明 |
|------|------|
| **定义** | 从正上方俯视的二维平面视图。PointPillars 将三维点云投影到 X-Y 平面（忽略 Z 轴高度），在 BEV 特征图上运行 2D CNN 进行检测 |
| **代码实现** | `pillarScatterKernels.cu:80` — `spatial_feature_data[y*featureX + x] = pillarSM[...]` |
| **使用示例** | BEV 特征图尺寸为 `(1, 64, 248, 216)` — 64 通道，H=496/2, W=432/2 |
| **相关概念** | [[Pillar]], [[PillarScatter]], [[特征图]] |

### 1.5 点云强度 (Intensity / Reflectance)

| 项目 | 说明 |
|------|------|
| **定义** | 激光雷达接收到的返回信号强度，反映目标物体表面的反射率。在点云中作为每个点的第 4 个通道，用于区分不同材质（如车道线、车牌、行人衣物等） |
| **代码实现** | `preprocess_kernels.cu:49` — `atomicExch(address+3, point.w);` point.w 即为 intensity |
| **使用示例** | 原始点云 4 通道: `(x, y, z, intensity)`, 扩展为 10 通道后 intensity 仍在第 4 位 |
| **相关概念** | [[点云]], [[10通道特征]] |

---

## 二、PointPillars 算法

### 2.1 体素化 (Voxelization)

| 项目 | 说明 |
|------|------|
| **定义** | 将无序点云分配到对应的 Pillar 网格中的过程。每个点根据其 X-Y 坐标映射到唯一的 Pillar ID |
| **代码实现** | `preprocess_kernels.cu:37-40` — `voxel_index = voxel_idy * grid_x_size + voxel_idx` |
| **使用示例** | 20285 个输入点 → 3384 个 Pillar（000000.bin 帧），压缩比约 6:1 |
| **相关概念** | [[Pillar]], [[体素]], [[随机选择]], [[MAX_VOXELS]] |

### 2.2 随机选择 (Random Sampling in Voxelization)

| 项目 | 说明 |
|------|------|
| **定义** | 当多个点落入同一 Pillar 时，使用 `atomicAdd` 无锁竞争地选取最多 32 个点。由于 GPU 线程调度不确定性，具体哪些点被选中是随机的 |
| **代码实现** | `preprocess_kernels.cu:42-49` — `uint point_id = atomicAdd(&mask[voxel_index], 1); if (point_id >= 32) return;` |
| **使用示例** | README 明确说明 "GenerateVoxels has random output since GPU processes all points simultaneously" |
| **相关概念** | [[AtomicAdd]], [[体素化]], [[MAX_POINTS_PER_PILLAR]] |

### 2.3 MAX_VOXELS (最大 Pillar 数)

| 项目 | 说明 |
|------|------|
| **定义** | 单帧点云中最多保留的有效 Pillar 数量（40000）。用于预分配 GPU 显存。如果实际有效 Pillar 超过此值，超出的会被丢弃；如果不足，剩余部分填充 0 |
| **代码实现** | `params.h:19` — `const int MAX_VOXELS = 40000;` |
| **使用示例** | 所有 GPU buffer 的大小都基于 MAX_VOXELS 预分配（如 `voxel_features_size_ = MAX_VOXELS * 32 * 4 * sizeof(float)`） |
| **相关概念** | [[Pillar]], [[cudaMallocManaged]], [[显存管理]] |

### 2.4 MAX_POINTS_PER_PILLAR (每 Pillar 最大点数)

| 项目 | 说明 |
|------|------|
| **定义** | 每个 Pillar 内最多保留的点数，设为 32。少于 32 个点的 Pillar 用 0 填充，超出部分被丢弃 |
| **代码实现** | `params.h:35` — `const int max_num_points_per_pillar = 32;` |
| **使用示例** | `kernel.h:28` — `const int POINTS_PER_VOXEL = 32;` |
| **相关概念** | [[Pillar]], [[随机选择]] |

### 2.5 10 通道特征 (10-Channel Features)

| 项目 | 说明 |
|------|------|
| **定义** | 从原始点云 4 通道 (x, y, z, intensity) 扩展而来的 10 通道 Pillar 特征，是神经网络的输入。通道 1-4 为原始值，5-7 为 Pillar 内点均值偏移，8-10 为到 Pillar 几何中心的偏移 |
| **代码实现** | `preprocess_kernels.cu:249-271` — 10 个特征通道的赋值逻辑 |
| **使用示例** | 特征顺序: `[x, y, z, intensity, x-mean_x, y-mean_y, z-mean_z, x-cx, y-cy, z-cz]` |
| **相关概念** | [[点云]], [[Pillar]], [[均值]] |

### 2.6 PillarScatter (Pillar 散射)

| 项目 | 说明 |
|------|------|
| **定义** | 将稀疏的 Pillar 特征 (K, C, P) 映射到密集的 BEV 特征图 (1, C, H, W) 的操作。K 是有效 Pillar 数，C=64 是特征通道，P=32 是每 Pillar 点数。通过 Pillar 的 X-Y 坐标索引将特征"放置"到二维网格对应位置 |
| **代码实现** | `pillarScatterKernels.cu:53-82` — `pillarScatterFloatkernel` |
| **使用示例** | 输入: Pillar 特征 (K, 64, 32)，输出: BEV 特征图 (1, 64, 248, 216) |
| **相关概念** | [[BEV]], [[PPScatterPlugin]], [[TensorRT Plugin]] |

### 2.7 2D CNN Backbone (二维卷积骨干网络)

| 项目 | 说明 |
|------|------|
| **定义** | PointPillars 的核心神经网络部分，运行在 BEV 特征图上。由一个自上而下的特征金字塔网络（类似 SSD）组成，逐步下采样并融合多尺度特征，最终输出到检测头 |
| **代码实现** | 实现在 ONNX 模型中，由 TensorRT 编译执行。下采样倍率为 2（feature_size = grid_size / 2） |
| **使用示例** | 输入: `(1, 64, 496, 432)` → 输出: `(1, 384, 248, 216)` 多尺度特征 |
| **相关概念** | [[BEV]], [[TensorRT]], [[ONNX]], [[检测头]] |

### 2.8 检测头 (Detection Heads)

| 项目 | 说明 |
|------|------|
| **定义** | 2D CNN Backbone 输出的三个并行的 1×1 卷积层，分别预测: (1) 类别分类分数， (2) 边界框回归偏移量，(3) 方向分类分数 |
| **代码实现** | ONNX 模型输出三个张量: `cls_preds`, `box_preds`, `dir_cls_preds` |
| **使用示例** | `cls_preds: (248, 216, 18)` — 3类 × 2方向 × 每网格1 anchor，18维 |
| **相关概念** | [[Anchor]], [[Sigmoid]], [[方向分类]] |

---

## 三、CUDA 并行计算

### 3.1 CUDA Kernel (CUDA 核函数)

| 项目 | 说明 |
|------|------|
| **定义** | 在 GPU 上并行执行的函数，由 `__global__` 修饰符声明。每个 Kernel 由大量线程同时运行，通过 `<<<blocks, threads>>>` 语法启动 |
| **代码实现** | 6 个 Kernel 函数分布于: `preprocess_kernels.cu` (3个), `postprocess_kernels.cu` (1个), `pillarScatterKernels.cu` (2个) |
| **使用示例** | `generateVoxels_random_kernel<<<blocks, threads, 0, stream>>>(points, ...)` |
| **相关概念** | [[Thread]], [[Block]], [[Grid]], [[Stream]] |

### 3.2 Thread / Block / Grid (线程层次)

| 术语 | 说明 | 代码示例 |
|------|------|----------|
| **Thread** | GPU 最小执行单元，通过 `threadIdx` 获取自身 ID | `threadIdx.x` |
| **Block** | 一组线程的集合（最多 1024 线程），Block 内线程可通过 `__shared__` 共享内存通信 | `dim3 threads(32, 32)` |
| **Grid** | Block 的集合，覆盖所有数据 | `dim3 blocks((N + 255) / 256)` |
| **Warp** | 32 个线程的调度单元，单指令多线程 (SIMT) 执行。一个 Warp 内的 32 个线程同时执行同一条指令 | `kernel.h:29 — WARP_SIZE = 32` |

**代码实现**: `kernel.h:27-32`
```cpp
const int THREADS_FOR_VOXEL = 256;
const int WARP_SIZE = 32;
const int WARPS_PER_BLOCK = 4;
const int PILLARS_PER_BLOCK = 64;
```

**相关概念**: [[CUDA Kernel]], [[Shared Memory]], [[AtomicAdd]]

### 3.3 Shared Memory (共享内存)

| 项目 | 说明 |
|------|------|
| **定义** | GPU Block 内所有线程共享的高速 on-chip 内存（~48KB/Block）。访问延迟远低于全局内存，用于 Block 内线程间的数据交换 |
| **代码实现** | `preprocess_kernels.cu:202-206` — `__shared__ float4 pillarSM[WARPS_PER_BLOCK][WARP_SIZE]` |
| **使用示例** | `generateFeatures_kernel` 中，每个 Warp 将 Pillar 数据加载到共享内存，计算均值后再写回全局内存 |
| **相关概念** | [[CUDA Kernel]], [[Warp]], [[AtomicAdd]] |

### 3.4 AtomicAdd / AtomicExch (原子操作)

| 项目 | 说明 |
|------|------|
| **定义** | GPU 上的无锁原子操作。`atomicAdd` 原子性地将值加到目标地址并返回旧值；`atomicExch` 原子性地交换值。用于处理多个线程同时写入同一内存位置的竞争条件 |
| **代码实现** | `preprocess_kernels.cu:42-49` |
| **使用示例** | 体素化中，多个点可能落入同一 Pillar：<br>`uint point_id = atomicAdd(&mask[voxel_index], 1);` // 原子计数器，获取该点在此 Pillar 中的序号 |
| **相关概念** | [[体素化]], [[随机选择]], [[竞争条件]] |

### 3.5 CUDA Stream (CUDA 流)

| 项目 | 说明 |
|------|------|
| **定义** | GPU 操作的有序队列。同一 Stream 内的操作顺序执行；不同 Stream 间可并行执行。用于实现 Kernel 执行与数据拷贝的重叠 |
| **代码实现** | `pointpillar.h:65` — `cudaStream_t stream_` |
| **使用示例** | 所有 Kernel 启动和 `cudaMemsetAsync` 都传入同一 stream，保证操作有序 |
| **相关概念** | [[CUDA Kernel]], [[cudaEvent]] |

### 3.6 cudaMallocManaged (统一内存)

| 项目 | 说明 |
|------|------|
| **定义** | CUDA 统一内存分配函数。分配的内存在 CPU 和 GPU 端均可直接访问，由 CUDA 运行时自动管理数据迁移，简化了显式的 `cudaMemcpy` 调用 |
| **代码实现** | `pointpillar.cpp:165-166` — `cudaMallocManaged((void **)&voxel_features_, voxel_features_size_)` |
| **使用示例** | 所有中间张量均使用 `cudaMallocManaged` 分配，CPU 可直接读取 GPU 计算结果 |
| **相关概念** | [[显存管理]], [[CUDA Stream]] |

### 3.7 cudaEvent (CUDA 事件)

| 项目 | 说明 |
|------|------|
| **定义** | GPU 时间戳标记，用于精确测量 GPU 操作耗时。通过 `cudaEventRecord` 插入时间戳到 Stream，`cudaEventElapsedTime` 计算差值 |
| **代码实现** | `pointpillar.cpp:224-237` |
| **使用示例** | `cudaEventRecord(start, stream_); kernel<<<...>>>(); cudaEventRecord(stop, stream_); cudaEventElapsedTime(&ms, start, stop);` |
| **相关概念** | [[CUDA Stream]], [[性能分析]] |

### 3.8 SM / Compute Capability (流处理器架构)

| 项目 | 说明 |
|------|------|
| **定义** | SM (Streaming Multiprocessor) 是 GPU 的计算核心单元。Compute Capability (计算能力) 以 `major.minor` 格式表示 GPU 架构版本，决定可用的 CUDA 功能和优化策略。RTX 4090 为 SM 8.9 (Ada Lovelace) |
| **代码实现** | `CMakeLists.txt:38-43` — `-gencode arch=compute_89,code=sm_89` |
| **使用示例** | SM 架构列表: 60(Pascal), 70(Volta), 75(Turing), 80(A100), 86(RTX 3000), 89(RTX 4000) |
| **相关概念** | [[CUDA Kernel]], [[FP16]] |

---

## 四、TensorRT 推理引擎

### 4.1 TensorRT Engine (推理引擎)

| 项目 | 说明 |
|------|------|
| **定义** | 针对特定模型和 GPU 架构高度优化的推理可执行文件。TensorRT 将 ONNX 模型解析、图优化、层融合、Kernel 调优后，生成最优执行计划并序列化为二进制 Engine |
| **代码实现** | `pointpillar.cpp:73` — `engine_ = builder->buildEngineWithConfig(*network, *networkConfig)` |
| **使用示例** | Engine 文件以 `.cache` 扩展名保存在 `model/` 目录，后续启动直接反序列化 |
| **相关概念** | [[ONNX]], [[Builder]], [[ExecutionContext]], [[FP16]] |

### 4.2 ONNX (Open Neural Network Exchange)

| 项目 | 说明 |
|------|------|
| **定义** | 开放的深度学习模型交换格式，用于在不同框架间迁移模型。本项目将 PyTorch (OpenPCDet) 训练的模型导出为 ONNX 格式，再由 TensorRT 解析优化 |
| **代码实现** | `tool/exporter.py:126-135` — `torch.onnx.export(model, dummy_input, "pointpillar_raw.onnx", opset_version=11)` |
| **使用示例** | ONNX 模型经 `simplifier_onnx.py` 裁剪掉 PyTorch 特有的预处理/后处理子图后，通过 `nvonnxparser::createParser` 加载到 TRT |
| **相关概念** | [[TensorRT Engine]], [[ONNX Parser]], [[GraphSurgeon]] |

### 4.3 ONNX Parser (ONNX 解析器)

| 项目 | 说明 |
|------|------|
| **定义** | TensorRT 的 ONNX 模型导入组件，将 ONNX 计算图翻译为 TensorRT 内部网络表示 (INetworkDefinition) |
| **代码实现** | `pointpillar.cpp:54-55` — `auto parser = nvonnxparser::createParser(*network, gLogger_)` |
| **使用示例** | `parser->parseFromFile(modelFile.data(), ...)` 解析 ONNX 文件 |
| **相关概念** | [[ONNX]], [[TensorRT Engine]] |

### 4.4 Builder / BuilderConfig (引擎构建器)

| 项目 | 说明 |
|------|------|
| **定义** | TensorRT 引擎构建器，负责将网络定义编译为优化后的执行引擎。BuilderConfig 控制构建参数，如最大 Workspace 大小、FP16 标志、最大 Batch Size 等 |
| **代码实现** | `pointpillar.cpp:47-71` |
| **使用示例** | `builder->setMaxBatchSize(1); networkConfig->setMaxWorkspaceSize(1 << 30);` |
| **相关概念** | [[TensorRT Engine]], [[ExecutionContext]], [[FP16]] |

### 4.5 ExecutionContext (执行上下文)

| 项目 | 说明 |
|------|------|
| **定义** | TensorRT 引擎的执行实例，持有推理所需的中间状态。多个 Context 可共享同一个 Engine，实现多流并发推理 |
| **代码实现** | `pointpillar.cpp:133` — `context_ = engine_->createExecutionContext()` |
| **使用示例** | `context_->enqueueV2(buffers, stream_, &start_)` 异步执行推理 |
| **相关概念** | [[TensorRT Engine]], [[CUDA Stream]] |

### 4.6 TensorRT Plugin (自定义插件)

| 项目 | 说明 |
|------|------|
| **定义** | 当 ONNX 标准算子无法表达特定操作时，通过实现 `IPluginV2DynamicExt` 接口创建自定义层，嵌入 TensorRT 计算图中执行。PPScatterPlugin 将稀疏 Pillar 特征映射为密集 BEV 特征图 |
| **代码实现** | `pillarScatter.cpp:32-75` — `PPScatterPlugin` 类实现 |
| **使用示例** | `REGISTER_TENSORRT_PLUGIN(PPScatterPluginCreator)` 自动注册插件 |
| **相关概念** | [[PillarScatter]], [[ONNX]] |

### 4.7 FP16 (半精度浮点)

| 项目 | 说明 |
|------|------|
| **定义** | 16 位浮点数格式 (Half Precision)。相比 FP32 节省一半显存和带宽，在支持 Tensor Core 的 GPU 上推理速度可提升近 2 倍，精度损失可忽略不计 |
| **代码实现** | `pointpillar.cpp:64-66` — ARM 平台自动启用 `kFP16` |
| **使用示例** | `pillarScatterKernels.cu` 同时实现了 FP32 (`pillarScatterFloatkernel`) 和 FP16 (`pillarScatterHalfkernel`) 两套 Kernel |
| **相关概念** | [[TensorRT Engine]], [[SM]] |

### 4.8 GraphSurgeon (图手术刀)

| 项目 | 说明 |
|------|------|
| **定义** | NVIDIA 提供的 ONNX 图编辑工具，可对 ONNX 模型进行子图裁剪、节点替换、常量折叠等操作。本项目用它移除 PyTorch 中不需要的预处理/后处理子图 |
| **代码实现** | `tool/simplifier_onnx.py:simplify_preprocess()`, `simplify_postprocess()` |
| **使用示例** | 将训练用的 Voxel 生成逻辑替换为 dummy 输入，保留纯推理子图 |
| **相关概念** | [[ONNX]], [[onnxsim]] |

### 4.9 Engine 缓存 (Engine Serialization)

| 项目 | 说明 |
|------|------|
| **定义** | TensorRT Engine 编译耗时较长（数十秒），将构建完成的 Engine 序列化到磁盘（`.cache` 文件），后续启动直接反序列化加载，实现秒级启动 |
| **代码实现** | `pointpillar.cpp:82-92` — `auto trtModelStream = engine_->serialize();` |
| **使用示例** | 首次运行生成 `pointpillar.onnx.cache`；后续运行检测到缓存直接 `deserializeCudaEngine()` |
| **相关概念** | [[TensorRT Engine]], [[Builder]] |

---

## 五、目标检测通用概念

### 5.1 Anchor (锚框)

| 项目 | 说明 |
|------|------|
| **定义** | 预定义的参考边界框模板，作为检测头回归的初始猜测。每个 BEV 网格位置放置多个不同尺寸和角度的 Anchor，网络预测相对于 Anchor 的偏移量 |
| **代码实现** | `params.h:46-52` — 6 个 Anchor 模板: Car(3.9,1.6,1.56)×2方向 + Ped(0.8,0.6,1.73)×2方向 + Cyc(1.76,0.6,1.73)×2方向 |
| **使用示例** | `postprocess_kernels.cu:73-90` — Anchor 解码：`x = box_enc[0]*diagonal + xa; w = exp(box_enc[3]) * dxa` |
| **相关概念** | [[检测头]], [[NMS]], [[方向分类]] |

### 5.2 Sigmoid (S型激活函数)

| 项目 | 说明 |
|------|------|
| **定义** | $\sigma(x) = 1/(1+e^{-x})$，将任意实数映射到 (0,1) 区间，作为分类置信度。在后处理 Kernel 中将网络输出的 logits 转换为概率 |
| **代码实现** | `postprocess_kernels.cu:20` — `__device__ float sigmoid(const float x) { return 1.0f / (1.0f + expf(-x)); }` |
| **使用示例** | `float max_score = sigmoid(scores[0]);` → 得到类别置信度概率 |
| **相关概念** | [[检测头]], [[Score Threshold]] |

### 5.3 IoU (Intersection over Union / 交并比)

| 项目 | 说明 |
|------|------|
| **定义** | 衡量两个边界框重叠度的指标：相交面积 / 相并面积。NMS 中用于判断两个检测框是否为同一目标 |
| **代码实现** | `postprocess.cpp:83-171` — `box_overlap()` 函数计算旋转框交并比 |
| **使用示例** | 旋转 IoU 通过多边形交点法：计算两个旋转矩形的 4 条边交点 → 按极角排序 → 求凸多边形面积 |
| **相关概念** | [[NMS]], [[Bndbox]] |

### 5.4 NMS (Non-Maximum Suppression / 非极大值抑制)

| 项目 | 说明 |
|------|------|
| **定义** | 后处理步骤，去除重叠的冗余检测框。按置信度降序排列，依次取最高分框，抑制所有与其 IoU ≥ 阈值的其他框 |
| **代码实现** | `postprocess.cpp:174-199` — `nms_cpu()` 函数 |
| **使用示例** | `nms_thresh = 0.01` — 极低的阈值说明模型本身已较少产生冗余框 |
| **相关概念** | [[IoU]], [[Bndbox]], [[Score Threshold]] |

### 5.5 Bndbox (3D 边界框)

| 项目 | 说明 |
|------|------|
| **定义** | 7 参数表示的 3D 检测框：`(x, y, z)` 中心坐标，`(w, l, h)` 宽长高，`yaw` 偏航角（绕 Z 轴旋转），加上类别 ID 和置信度共 9 个值 |
| **代码实现** | `postprocess.h:27-40` — `struct Bndbox { float x, y, z, w, l, h, rt; int id; float score; }` |
| **使用示例** | 输出格式: `8.70 -1.82 -0.69 1.11 0.71 1.81 4.84 1 0.76` (Car, 76% 置信度) |
| **相关概念** | [[Anchor]], [[IoU]], [[NMS]] |

### 5.6 方向分类 (Direction Classification)

| 项目 | 说明 |
|------|------|
| **定义** | Anchor 框不能区分 0° 和 180° 方向（对称性），通过额外的 2 分类头 (dir_cls) 判断目标真实朝向是 0° 还是 180°。$yaw_{final} = yaw_{reg} + dir\_label \times \pi$ |
| **代码实现** | `postprocess_kernels.cu:93-97` |
| **使用示例** | `dir_label = dir_cls_input[0] > dir_cls_input[1] ? 0 : 1; yaw = val - floor(val/π)*π + dir_offset + dir_label*π` |
| **相关概念** | [[Anchor]], [[检测头]] |

### 5.7 Score Threshold (置信度阈值)

| 项目 | 说明 |
|------|------|
| **定义** | 后处理中过滤低置信度检测框的阈值。Sigmoid 输出的分类概率低于此值的框被直接丢弃 |
| **代码实现** | `params.h:56` — `const float score_thresh = 0.1;` |
| **使用示例** | 100 个候选 Anchor → Sigmoid + 0.1 阈值过滤 → ~10-24 个有效检测框 |
| **相关概念** | [[Sigmoid]], [[NMS]] |

---

## 六、KITTI 数据集

### 6.1 KITTI Dataset

| 项目 | 说明 |
|------|------|
| **定义** | 自动驾驶领域最广泛使用的公开基准数据集，包含激光雷达点云、双目图像、GPS/IMU 数据。3D 检测任务标注了 Car (汽车)、Pedestrian (行人)、Cyclist (骑行者) 三类目标 |
| **代码实现** | `params.h:24` — `num_classes=3; class_name={"Car","Pedestrian","Cyclist"}` |
| **使用示例** | Velodyne HDL-64E 激光雷达，10Hz 采集频率，每帧约 12 万个点。本项目的 10 帧测试数据来自 KITTI 验证集 |
| **相关概念** | [[点云]], [[KITTI 格式]], [[AP]] |

### 6.2 KITTI 点云格式 (.bin)

| 项目 | 说明 |
|------|------|
| **定义** | KITTI 数据集的激光雷达点云存储格式：连续的 float32 二进制数组，每 4 个 float 为一个点 (x, y, z, intensity)，无文件头 |
| **代码实现** | `main.cpp:67-98` — `loadData()` 函数直接读取为 float 数组 |
| **使用示例** | 000000.bin 文件: 20285 个点 × 4 floats × 4 bytes = 324560 bytes |
| **相关概念** | [[点云]], [[KITTI]] |

### 6.3 KITTI 评测指标 (AP / R11)

| 项目 | 说明 |
|------|------|
| **定义** | Average Precision (平均精度) 是 3D 检测的核心指标。R11 表示在 0-0.9 共 11 个等间距 Recall 点计算插值 AP。moderate 难度是标准评测设置 |
| **代码实现** | `eval/kitti-object-eval-python/evaluate.py` |
| **使用示例** | Car@R11 moderate = 77.02% — 即 Car 类在中等难度下的 11 点平均精度 |
| **相关概念** | [[KITTI]], [[NMS]] |

---

## 七、构建与工程

### 7.1 CMake + CUDA 项目结构

| 项目 | 说明 |
|------|------|
| **定义** | 使用 CMake 构建系统管理 CUDA/NVCC 和 C++/GCC 混合编译。`find_package(CUDA)` 定位 CUDA Toolkit，`cuda_add_executable` 自动混合编译 `.cu` 和 `.cpp` 文件 |
| **代码实现** | `CMakeLists.txt:16-18` — `find_package(CUDA REQUIRED); cuda_add_executable(demo main.cpp ${SOURCE_FILES})` |
| **使用示例** | `.cu` 文件由 NVCC 编译为 GPU 目标码，`.cpp` 文件由 GCC 编译，最终统一链接 |
| **相关概念** | [[SM]], [[NVCC]] |

### 7.2 NVCC (NVIDIA CUDA Compiler)

| 项目 | 说明 |
|------|------|
| **定义** | NVIDIA 的 CUDA C/C++ 编译器，将 `.cu` 文件分离为设备代码（GPU）和主机代码（CPU），分别用不同的编译器处理后链接 |
| **代码实现** | `CMakeLists.txt:45-48` — `CUDA_NVCC_FLAGS: -ccbin ${CMAKE_CXX_COMPILER}` |
| **使用示例** | `nvcc -gencode arch=compute_89,code=sm_89` 为 RTX 4090 生成最优机器码 |
| **相关概念** | [[SM]], [[CUDA Kernel]] |

### 7.3 Git LFS (Large File Storage)

| 项目 | 说明 |
|------|------|
| **定义** | Git 的大文件存储扩展。大文件（如 .onnx 模型、.bin 点云数据）在仓库中只存储指针（~130 byte），实际二进制内容存储在 LFS 服务器上，通过 `git lfs pull` 按需下载 |
| **代码实现** | `.gitattributes: *.onnx filter=lfs diff=lfs merge=lfs` |
| **使用示例** | `model/pointpillar.onnx` — git 中 133 bytes (指针)，实际 19MB (LFS 对象) |
| **相关概念** | [[ONNX]], [[KITTI 点云格式]] |

### 7.4 Git Submodule (子模块)

| 项目 | 说明 |
|------|------|
| **定义** | 将一个 Git 仓库嵌套在另一个仓库中。本项目通过 submodule 引入 OpenPCDet (训练框架) 和 kitti-object-eval-python (评测工具) |
| **代码实现** | `.gitmodules` 文件定义了 submodule 的 URL 和路径 |
| **使用示例** | `OpenPCDet/` 和 `eval/kitti-object-eval-python/` 是两个子模块，需要 `git submodule update --init` 初始化 |
| **相关概念** | [[KITTI]], [[ONNX]] |

---

## 附录: 术语索引

| 缩写 | 全称 | 中文 |
|------|------|------|
| BEV | Bird's Eye View | 鸟瞰图 |
| NMS | Non-Maximum Suppression | 非极大值抑制 |
| IoU | Intersection over Union | 交并比 |
| AP | Average Precision | 平均精度 |
| CNN | Convolutional Neural Network | 卷积神经网络 |
| TRT | TensorRT | — |
| SM | Streaming Multiprocessor | 流多处理器 |
| SIMT | Single Instruction Multiple Threads | 单指令多线程 |
| FP16/FP32 | 16/32-bit Floating Point | 半/单精度浮点 |
| ONNX | Open Neural Network Exchange | 开放神经网络交换格式 |
| NVCC | NVIDIA CUDA Compiler | NVIDIA CUDA 编译器 |
| KITTI | Karlsruhe Institute of Technology and Toyota Technological Institute | — |
| LFS | Large File Storage | 大文件存储 |
| JIT | Just-In-Time | 即时编译 |
