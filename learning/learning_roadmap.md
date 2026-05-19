# CUDA-PointPillars 学习路线图

## 学习路径总览

```mermaid
flowchart TD
    P1[阶段1: 环境与工具链] --> P2[阶段2: 算法理论基础]
    P1 --> P3[阶段3: CUDA 编程基础]
    P2 --> P4[阶段4: 预处理管线]
    P3 --> P4
    P4 --> P5[阶段5: TensorRT 推理引擎]
    P3 --> P5
    P5 --> P6[阶段6: 自定义 TRT 插件]
    P3 --> P6
    P4 --> P7[阶段7: 后处理管线]
    P2 --> P7
    P6 --> P8[阶段8: 全链路集成]
    P7 --> P8
    P5 --> P8
    P8 --> P9[阶段9: 性能优化与调优]
```

每个阶段按 **难度** (⭐~⭐⭐⭐⭐⭐)、**预计耗时**、**前置依赖** 标注，推荐按阶段编号顺序学习。

---

## 阶段 1: 环境与工具链

```
难度: ⭐⭐  |  预计耗时: 2-4 小时  |  前置: 无
```

### 学习目标

- 能在本地机器上成功编译并运行 demo
- 理解 CMake + CUDA 混合编译原理
- 掌握 git-lfs 大文件管理流程

### 涉及文件

| 文件 | 角色 |
|------|------|
| `CMakeLists.txt` | 构建配置: CUDA 查找、TensorRT 路径、SM 架构 |
| `.gitattributes` | LFS 文件类型定义 |
| `.gitmodules` | 子模块配置 |
| `README.md` | 官方文档 |

### 学习重点

1. **CMakeLists.txt 结构解读**
   - `find_package(CUDA REQUIRED)` — 如何定位 CUDA Toolkit
   - `cuda_add_executable()` — 混合编译 .cu + .cpp 的机制
   - `-gencode arch=compute_XX,code=sm_XX` — 为不同 GPU 架构生成代码
   - `target_link_libraries` — 链接 nvinfer、nvonnxparser 库

2. **SM 架构选择**
   - 理解 `arch=compute_XX` (PTX) vs `code=sm_XX` (SASS) 的区别
   - 为自己 GPU 选择正确的 SM 版本号

3. **依赖库定位**
   - TensorRT 头文件路径: `/usr/include/x86_64-linux-gnu/`
   - TensorRT 库文件路径: `/usr/lib/x86_64-linux-gnu/`
   - CUDA 库版本兼容性 (CUDA 11 编译 + CUDA 12 运行时)

### 推荐学习方法

- **动手实践**: 先按 README 和 [how_to_run_demo.md](./how_to_run_demo.md) 跑通 demo
- **对比学习**: 对比修改前后的 CMakeLists.txt diff，理解每个修改的原因
- **实验验证**: 尝试去掉某个 SM 版本号重新编译，观察是否还能运行

### 自检问题

- [ ] 能独立在新机器上从零搭建环境并跑通 demo
- [ ] 理解 CUDA 11.8 编译 + CUDA 12.6 运行时共存的原因
- [ ] 知道如何为 RTX 3090 / A100 / H100 修改 CMakeLists.txt

---

## 阶段 2: 算法理论基础

```
难度: ⭐⭐  |  预计耗时: 4-6 小时  |  前置: 无
```

### 学习目标

- 理解 PointPillars 论文的核心思想和算法流程
- 掌握 3D 目标检测的基本概念 (Anchor、NMS、IoU)
- 能够手动画出从点云到检测框的完整数据流

### 涉及文件

| 文件 | 角色 |
|------|------|
| `include/params.h` | 所有算法超参数集中定义 |
| `include/postprocess.h` | Bndbox 结构体、NMS 声明 |

### 学习重点

1. **PointPillars 算法管线 (纯概念层)**
   ```
   点云 → 体素化(Pillar划分) → 特征扩展(4→10通道) 
        → PillarScatter(稀疏→密集) → 2D CNN Backbone 
        → 检测头(分类+回归+方向) → Anchor解码 → NMS → 3D框
   ```

2. **params.h 参数全景图**
   - 检测范围: `min/max_x/y/z_range` 定义了 3D 感知域
   - Pillar 网格: `pillar_x/y_size=0.16` → grid=432×496
   - Anchor 设计: 3 类 × 2 方向 = 6 个模板
   - 阈值: `score_thresh=0.1`, `nms_thresh=0.01`

3. **Anchor 机制深入**
   - 为什么 Car 的 Anchor 是 (3.9, 1.6, 1.56)？
   - 2 个方向 (0° 和 90°) 的意义
   - Anchor 解码的数学公式

4. **NMS 原理**
   - 标准 NMS vs 旋转框 NMS
   - IoU 阈值选 0.01 的原因 (PointPillars 本身输出框较少)

### 推荐学习方法

- **论文精读**: [PointPillars 原始论文](https://arxiv.org/abs/1812.05784)
- **画图理解**: 手绘或用心智图画出算法全流程
- **参数实验**: 修改 `score_thresh` 和 `nms_thresh` 观察输出框数量变化

### 自检问题

- [ ] 能说清楚为什么选择 Pillar 而不是 3D Voxel
- [ ] 能解释 Anchor 尺寸是如何设计的
- [ ] 理解 10 通道特征中每层通道的物理含义
- [ ] 能说明点云从 (N,4) 到最终 (M,9) 的完整维度变化

---

## 阶段 3: CUDA 编程基础

```
难度: ⭐⭐⭐  |  预计耗时: 8-12 小时  |  前置: C++ 基础
```

### 学习目标

- 理解 GPU 并行编程模型 (SIMT)
- 掌握 CUDA 内存层次 (Global / Shared / Register)
- 能阅读和编写简单的 CUDA Kernel
- 理解原子操作和 Warp 级并行

### 涉及文件

| 文件 | 角色 |
|------|------|
| `include/kernel.h` | 所有 Kernel 函数声明、宏定义、常量 |

### 学习重点

1. **CUDA 线程层次**
   ```
   Grid → Block (x,y,z) → Thread (x,y,z)
       每个 Block 最多 1024 个 Thread
       线程通过 blockIdx + threadIdx 获取全局索引
   ```

2. **内存模型**
   | 内存类型 | 范围 | 速度 | 本项目使用 |
   |----------|------|------|-----------|
   | Global Memory | 所有线程 | 慢 | 输入/输出 buffer |
   | Shared Memory (`__shared__`) | Block 内 | 快 | Pillar 均值计算 |
   | Register | 单线程 | 最快 | 临时变量 |

3. **`kernel.h` 核心常量**
   - `THREADS_FOR_VOXEL=256` — 体素化每 Block 线程数
   - `WARP_SIZE=32` — 一个 Warp 处理一个 Pillar
   - `WARPS_PER_BLOCK=4` — 4 个 Warp 并发计算 4 个 Pillar
   - `PILLARS_PER_BLOCK=64` — Scatter 每 Block 处理 64 个 Pillar

4. **原子操作 (`atomicAdd`, `atomicExch`)**
   - 为什么需要原子操作（多线程竞争写入同一 Pillar）
   - `atomicAdd` 返回旧值 → 利用返回值作为线程间序号
   - 原子操作对性能的影响

5. **异步流 (`cudaStream_t`)**
   - 同一 Stream 内操作顺序保证
   - `cudaMemsetAsync` / `cudaMemcpyAsync` 的异步语义

### 推荐学习方法

- **入门教程**: [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) — 精读前 3 章
- **代码走读**: 从 `preprocess_kernels.cu` 中最简单的 `generateVoxels_random_kernel` 开始
- **手写练习**: 写一个简单的向量加法 Kernel 并运行
- **调试工具**: 使用 `cuda-gdb` 或 `printf` 在 Kernel 中输出调试信息

### 自检问题

- [ ] 能计算 `threadIdx.x + blockIdx.x * blockDim.x` 的含义
- [ ] 理解 `<<<blocks, threads, 0, stream>>>` 各参数含义
- [ ] 知道 Shared Memory 和 Global Memory 的使用场景
- [ ] 能解释为什么体素化中要用 `atomicAdd`

---

## 阶段 4: 预处理管线

```
难度: ⭐⭐⭐⭐  |  预计耗时: 6-8 小时  |  前置: P2(算法) + P3(CUDA)
```

### 学习目标

- 深入理解点云体素化的 GPU 并行策略
- 掌握 4→10 通道特征生成的 Warp 级优化
- 理解 Unified Memory 在此模块中的使用模式

### 涉及文件

| 文件 | 要点 |
|------|------|
| `include/preprocess.h` | PreProcessCuda 类接口 |
| `src/preprocess.cpp` | 预处理调度器 |
| `src/preprocess_kernels.cu` | 3 个 CUDA Kernel |

### 学习重点

1. **generateVoxels_random_kernel — 体素化 (以点为中心)**
   - 一个 Thread 处理一个点 → 并行度 = 点云大小 (~20K 线程)
   - 点坐标 → Pillar 索引: `floor((x - min)/size)`
   - 范围裁剪: 超出 [x_min, x_max] × [y_min, y_max] × [z_min, z_max] 的点直接丢弃
   - `atomicAdd(&mask[index], 1)` 获取该点在 Pillar 中的序号
   - 最多 32 点/Pillar，超出直接 return

2. **generateBaseFeatures_kernel — 有效 Pillar 筛选**
   - 遍历所有 Pillar 位置 (432×496 个)
   - 将 mask 中 count > 0 的 Pillar 提取到紧凑数组
   - `atomicAdd(pillar_num, 1)` 分配全局 Pillar ID
   - 记录每个 Pillar 的坐标 (voxel_idxs) 和点数 (voxel_num)
   - 清零 mask 为下一帧做准备

3. **generateFeatures_kernel — 10 通道扩展 (Warp 级优化)**
   - **关键设计**: 1 Warp (32 threads) 处理 1 个 Pillar (32 points)
   - Block 内 4 个 Warp 并发处理 4 个 Pillar
   - Shared Memory 布局:
     ```
     pillarSM[4][32]       — 4 Pillar × 32 点坐标
     pillarSumSM[4]        — 4 Pillar 的点坐标累加和
     pillarOutSM[4][32][10] — 4 Pillar × 32 点 × 10 通道输出
     ```
   - 通道含义:
     ```
     [0-3]:  原始 x, y, z, intensity
     [4-6]:  x - mean_x, y - mean_y, z - mean_z  （点到 Pillar 内点均值的偏移）
     [7-9]:  x - cx, y - cy, z - cz  （点到 Pillar 几何中心的偏移）
     ```

### 推荐学习方法

- **逐行走读**: 在纸上画出 `pillarSM` 和 `pillarOutSM` 的 2D 数组布局
- **Warp 模拟**: 用 4 张卡片代表 4 个 Warp，模拟 `__syncthreads()` 同步点
- **数值验证**: 手动选一个 Pillar 中的 3 个点，计算均值，验证 Kernel 逻辑

### 自检问题

- [ ] 能画出 `generateFeatures_kernel` 中 Shared Memory 的布局
- [ ] 理解为什么要先做 `generateVoxels_random`，再做 `generateBaseFeatures`
- [ ] 知道每个 Warp 为什么固定 32 线程（硬件约束）
- [ ] 能说明三种同步方式: `__syncthreads()` vs `atomicAdd` vs 无同步

---

## 阶段 5: TensorRT 推理引擎

```
难度: ⭐⭐⭐  |  预计耗时: 4-6 小时  |  前置: P3(CUDA)
```

### 学习目标

- 理解 TensorRT 引擎的完整生命周期
- 掌握 ONNX 模型 → TRT Engine 的转换流程
- 理解引擎序列化/反序列化缓存机制

### 涉及文件

| 文件 | 要点 |
|------|------|
| `src/pointpillar.cpp` | TRT 类: Builder → Engine → Context |
| `tool/exporter.py` | PyTorch → ONNX 导出 |
| `tool/simplifier_onnx.py` | ONNX GraphSurgeon 图裁剪 |

### 学习重点

1. **TRT 类结构**
   ```
   TRT 构造函数:
   ├── 检查 .cache 文件是否存在
   ├── [不存在] Builder → Network → Parser → Config → Engine → Serialize
   └── [存在]   Runtime → Deserialize → Engine
   
   doinfer():
   └── context_->enqueueV2(buffers, stream, event)
   ```

2. **Engine 构建过程**
   - `createInferBuilder` → 创建构建器
   - `createNetworkV2(kEXPLICIT_BATCH)` → 使用显式 Batch 维度
   - `createParser(network, logger)` → ONNX 解析器
   - `createBuilderConfig()` → 配置 FP16、Workspace 大小
   - `buildEngineWithConfig()` → 编译优化（最耗时）

3. **Engine 缓存机制**
   - 首次运行: 解析 ONNX (~1s) + TRT 编译优化 (~30s)
   - 后续运行: 直接反序列化 (< 0.5s)
   - 何时需要清除缓存: 更换 ONNX 模型、更新 TRT 版本、更换 GPU

4. **I/O Binding**
   - `void* buffers[] = {features_input, voxel_idxs, params_input, cls_output, box_output, dir_cls_output}`
   - 6 个 buffer 对应 3 个输入 + 3 个输出
   - 顺序必须与 ONNX 模型的输入输出定义严格一致

5. **FP16 策略**
   ```cpp
   #if defined(__arm64__) || defined(__aarch64__)
       networkConfig->setFlag(nvinfer1::BuilderFlag::kFP16); // Jetson 启用
   #endif
   ```
   - ARM/Jetson 平台自动启用 FP16
   - x86_64/RTX 4090 使用 FP32（本项目默认）

### 推荐学习方法

- **工具尝试**: 用 `trtexec` CLI 工具手动转换 ONNX → TRT Engine
- **对比实验**: 分别测量首次构建 (buildEngine) 和缓存加载 (deserialize) 的耗时
- **ONNX 可视化**: 用 [Netron](https://netron.app/) 打开 `pointpillar.onnx` 查看网络结构

### 自检问题

- [ ] 能写出 TRT Engine 构建的 6 个核心步骤
- [ ] 理解 `kEXPLICIT_BATCH` vs 隐式 Batch 的区别
- [ ] 知道 6 个 I/O buffer 的数据类型和维度
- [ ] 能判断什么情况需要重新构建 Engine 缓存

---

## 阶段 6: 自定义 TensorRT 插件

```
难度: ⭐⭐⭐⭐⭐  |  预计耗时: 8-12 小时  |  前置: P3(CUDA) + P5(TensorRT)
```

### 学习目标

- 理解 `IPluginV2DynamicExt` 接口的全部方法
- 掌握 Plugin 的序列化/反序列化机制
- 能独立开发一个新的 TensorRT 自定义算子

### 涉及文件

| 文件 | 要点 |
|------|------|
| `include/pillarScatter.h` | PPScatterPlugin + Creator 声明 |
| `src/pillarScatter.cpp` | TRT 插件接口实现 (300+ 行) |
| `src/pillarScatterKernels.cu` | FP32 + FP16 双版本 Kernel |

### 学习重点

1. **Plugin 接口生命周期**
   ```
   PPScatterPluginCreator           PPScatterPlugin
   ├── getPluginName()              ├── clone()
   ├── createPlugin(name, fc)  ──→  ├── configurePlugin()  ← 动态形状
   ├── deserializePlugin(buf) ──→  ├── getOutputDimensions() ← 输出形状推导
   └── getFieldNames()              ├── supportsFormatCombination() ← 格式协商
                                    ├── enqueue() ← 核心: 调用 CUDA Kernel
                                    ├── serialize() / 构造(buffer) ← 持久化
                                    └── destroy()
   ```

2. **Creator vs Plugin 分工**
   - **Creator**: 工厂模式，负责创建和反序列化 Plugin 实例
   - **Plugin**: 运行实例，负责形状推导、格式协商、执行 CUDA Kernel

3. **enqueue() — 核心执行方法**
   - 根据输入数据类型分支 (kFLOAT → `pillarScatterFloatKernel`, kHALF → `pillarScatterHalfKernel`)
   - `cudaMemsetAsync` 清零输出 buffer
   - 从 `inputs[2]` (params_data) 读取有效 Pillar 数量

4. **supportsFormatCombination() — 格式协商**
   - 4 个 I/O (3 输入 + 1 输出) 的格式逐一检查
   - 输入 0 (特征): kFLOAT 或 kHALF, kLINEAR
   - 输入 1 (坐标): kINT32, kLINEAR
   - 输入 2 (参数): kINT32, kLINEAR
   - 输出 0: 与输入 0 同类型, kLINEAR 或 kHWC8

5. **FP16 格式差异**
   - FP32 (kLINEAR): `feature[i*H*W + y*W + x]`
   - FP16 (kHWC8): `feature[y*W*C_stride + x*C_stride + i]`, 其中 `C_stride = (C+7)/8*8`

6. **插件注册**
   ```cpp
   REGISTER_TENSORRT_PLUGIN(PPScatterPluginCreator);
   ```
   宏展开后向全局注册表注册 Creator，使 TRT 在解析 ONNX 时能找到自定义算子

### 推荐学习方法

- **官方文档**: [TensorRT Developer Guide - Extending TensorRT with Custom Layers](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#extending)
- **最小示例**: 先尝试实现一个简单的加法 Plugin（两个输入相加）
- **代码走读**: 按 Plugin 生命周期顺序 (构造 → configure → enqueue → serialize) 依次阅读
- **对比理解**: 对比 `pillarScatterFloatKernel` 和 `pillarScatterHalfKernel` 的异同

### 自检问题

- [ ] 能列出 `IPluginV2DynamicExt` 必须实现的 15+ 个虚函数
- [ ] 理解 Creator 和 Plugin 各自的生命周期
- [ ] 知道 `kLINEAR` 和 `kHWC8` 两种 Tensor 布局的区别
- [ ] 能独立实现一个简单的 TRT 自定义插件

---

## 阶段 7: 后处理管线

```
难度: ⭐⭐⭐  |  预计耗时: 4-6 小时  |  前置: P2(算法) + P3(CUDA)
```

### 学习目标

- 掌握 GPU 端 Anchor 解码的并行策略
- 理解方向分类的校正逻辑
- 深入理解旋转框 NMS 的 CPU 实现

### 涉及文件

| 文件 | 要点 |
|------|------|
| `include/postprocess.h` | Bndbox 结构体 + PostProcessCuda 类 |
| `src/postprocess.cpp` | 调度器 + CPU 端旋转框 NMS |
| `src/postprocess_kernels.cu` | GPU 端后处理 Kernel |

### 学习重点

1. **postprocess_kernel — GPU 端后处理**
   - Grid = BEV 网格点数 (248×216=53568)，Block = 6 Anchor
   - 每个 Thread 处理一个 Anchor 位置，判断是否保留
   - 处理流程:
     ```
     Sigmoid(分类 logits) → 取最大类别的 score
     → if score < 0.1: return (丢弃)
     → Anchor 解码 (box_encoding → 真实坐标)
     → 方向分类校正 yaw 角
     → atomicAdd(object_counter) 获取输出位置
     → 写入 bndbox_output
     ```

2. **Anchor 解码公式**
   ```
   diagonal = sqrt(dxa² + dya²)
   x = box_enc[0] * diagonal + xa
   y = box_enc[1] * diagonal + ya
   z = box_enc[2] * dza + za
   w = exp(box_enc[3]) * dxa
   l = exp(box_enc[4]) * dya
   h = exp(box_enc[5]) * dza
   yaw_raw = box_enc[6] + ra
   ```

3. **方向分类校正**
   - 网络预测 2 类方向 (dir_cls)，取 argmax 得到 0 或 1
   - yaw 限制到 [0, 2π): `yaw = yaw_raw - floor(yaw_raw/π)*π + dir_label*π + dir_offset`
   - 使用 `dir_offset = π/4` 避免角度边界歧义

4. **CPU 端 NMS**
   - 按 score 降序排序
   - 外层循环: 遍历候选框 (已排序)
   - 内层循环: 检查后续框的 IoU，超过阈值则抑制
   - `box_overlap()` 计算旋转框交并比:
     - 旋转 8 个角点
     - 求 16 个线段交点 + 8 个包含角点
     - 按极角排序 → 凸多边形面积公式

### 推荐学习方法

- **数值追踪**: 选一个具体 Anchor，手算一遍解码过程
- **可视化**: 将 NMS 前后的框画在一张图上，直观感受效果
- **对比实验**: 修改 score_thresh 观察候选框数量变化

### 自检问题

- [ ] 能写出 Anchor 解码的完整数学公式
- [ ] 理解为什么用 `exp()` 解码 w/l/h
- [ ] 能解释方向分类为什么不直接回归 yaw
- [ ] 理解旋转 IoU 计算的多边形交点法

---

## 阶段 8: 全链路集成

```
难度: ⭐⭐⭐⭐  |  预计耗时: 4-6 小时  |  前置: P4 + P5 + P6 + P7
```

### 学习目标

- 理解 PointPillar 编排器如何管理 GPU 显存和数据流
- 掌握 `main.cpp` 的完整应用流程
- 能独立修改管线（如更换模型、添加新后处理）

### 涉及文件

| 文件 | 要点 |
|------|------|
| `src/pointpillar.cpp` | PointPillar 类: 编排器 |
| `main.cpp` | 应用程序入口 |

### 学习重点

1. **PointPillar 编排器**
   ```
   PointPillar::PointPillar():
   ├── pre_  = new PreProcessCuda(stream)
   ├── trt_  = new TRT(modelFile, stream)
   ├── post_ = new PostProcessCuda(stream)
   └── 分配全部 GPU Buffer (约 90MB)
   
   PointPillar::doinfer():
   ├── pre_->generateVoxels()    ← Stage 1
   ├── pre_->generateFeatures()  ← Stage 2
   ├── trt_->doinfer(buffers)    ← Stage 3
   └── post_->doPostprocessCuda() + nms_cpu() ← Stage 4
   ```

2. **GPU 显存全景图**
   | Buffer | 大小 | 用途 |
   |--------|------|------|
   | voxel_features | 20.48 MB | 4 通道 Pillar 特征 |
   | voxel_num / voxel_idxs | 0.80 MB | Pillar 元数据 |
   | features_input | 51.20 MB | 10 通道 TRT 输入 |
   | cls / box / dir_cls_output | 15.20 MB | TRT 输出 |
   | bndbox_output | ~4 KB | 后处理输出 |
   | **总计** | **~88 MB** | — |

3. **main.cpp 应用流程**
   ```
   1. Getinfo()          — 查询 GPU 设备信息
   2. PointPillar 构造    — 分配显存 + 构建/加载 TRT Engine
   3. for 10 帧:
      ├── loadData()     — 读取 .bin 文件
      ├── cudaMemcpy     — 点云数据 → GPU
      ├── doinfer()      — 4 阶段推理
      ├── SaveBoxPred()  — 保存检测结果
      └── cudaFree       — 释放点云 buffer
   ```

4. **性能日志解读**
   ```
   TIME: generateVoxels:   0.014 ms    ← 预处理-体素化
   TIME: generateFeatures: 0.010 ms    ← 预处理-特征生成
   TIME: doinfer:          2.300 ms    ← TRT 推理
   TIME: doPostprocessCuda:0.200 ms    ← 后处理
   TIME: pointpillar:      2.500 ms    ← 总耗时
   ```

### 推荐学习方法

- **全链路追踪**: 用一个具体帧，追踪每一步的输入输出维度变化
- **断点调试**: 在 `doinfer()` 各阶段插入打印，观察中间数据
- **单元拆解**: 单独运行预处理得到特征，用 Python 验证数据正确性

### 自检问题

- [ ] 能复述 4 阶段推理的完整数据流
- [ ] 理解 `cudaMallocManaged` 在此项目中的优势
- [ ] 知道如何添加对第 4 个类别（如 Truck）的支持
- [ ] 能独立修改 `main.cpp` 以支持实时点云流而非文件输入

---

## 阶段 9: 性能优化与调优

```
难度: ⭐⭐⭐⭐⭐  |  预计耗时: 持续  |  前置: P8(全链路)
```

### 学习目标

- 掌握 CUDA Kernel 性能分析方法
- 理解 TensorRT 的优化技术和限制
- 能识别性能瓶颈并提出优化方案

### 学习重点

1. **当前性能基线**
   - RTX 4090: ~2.5ms (瓶颈在 TRT Inference 91%)
   - 体素化 + 特征生成 ≈ 0.024ms (仅占 1%)
   - 单帧理论最大吞吐: ~400 FPS

2. **优化方向**
   - TensorRT INT8 量化: 2× 速度提升，需校准数据
   - CUDA Graph: 消除 Kernel 启动开销 (每帧 ~0.01ms)
   - 多流并发: 利用 RTX 4090 的多 SM 并行处理多帧
   - 内存池复用: 避免 `cudaMalloc` 的运行时开销
   - 自定义 Kernel 融合: 合并 generateVoxels + generateFeatures

3. **分析工具**
   - `nvprof` / `nsys` — CUDA 性能分析
   - `trtexec --dumpProfile` — TensorRT 逐层耗时
   - Nsight Compute — Kernel 级性能分析

### 推荐学习方法

- **基准测量**: 先用 `cudaEvent` 建立精确的性能基线
- **逐层优化**: 每次只改一个变量，对比性能变化
- **阅读 TRT 日志**: 设置 `ILogger::Severity::kVERBOSE` 查看层融合和 Kernel 选择

---

## 快速通道 (有经验者)

如果已有 CUDA/TensorRT 经验，可以跳过部分阶段：

| 你的背景 | 可跳过的阶段 | 核心阶段 |
|----------|-------------|---------|
| 熟悉 CUDA | P3 | P4, P6 |
| 熟悉 TensorRT | P5 | P6, P8 |
| 熟悉 3D 检测 | P2 | P4, P7 |
| 熟悉 C++ 构建 | P1 | P8 |
| 全新入门 | — | 全部 (按顺序) |

### 最小核心路径

如果时间有限，至少要掌握：

```
P1(环境) → P2(算法) → P4(预处理) → P8(全链路)
                ↓
          P5(TensorRT) → P8
```

这 4 个阶段覆盖了项目的核心数据流和代码结构。

---

## 推荐学习资源

| 领域 | 资源 |
|------|------|
| CUDA 编程 | [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) |
| | [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) |
| TensorRT | [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/) |
| | [TensorRT Plugin Developer Guide](https://github.com/NVIDIA/TensorRT/tree/main/plugin) |
| PointPillars | [PointPillars Paper (Lang et al., 2019)](https://arxiv.org/abs/1812.05784) |
| | [OpenPCDet GitHub](https://github.com/open-mmlab/OpenPCDet) |
| 3D 检测 | [KITTI 3D Object Detection Benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) |
| CMake | [CMake Documentation](https://cmake.org/documentation/) |
| 本项目 | [架构分析报告](./architecture_analysis.md) |
| | [核心术语表](./glossary.md) |
| | [跑通流程指南](./how_to_run_demo.md) |

---

## 进度追踪表

| 阶段 | 状态 | 开始日期 | 完成日期 | 笔记 |
|------|------|----------|----------|------|
| 1. 环境与工具链 | ☐ | | | |
| 2. 算法理论基础 | ☐ | | | |
| 3. CUDA 编程基础 | ☐ | | | |
| 4. 预处理管线 | ☐ | | | |
| 5. TensorRT 推理引擎 | ☐ | | | |
| 6. 自定义 TRT 插件 | ☐ | | | |
| 7. 后处理管线 | ☐ | | | |
| 8. 全链路集成 | ☐ | | | |
| 9. 性能优化与调优 | ☐ | | | |
