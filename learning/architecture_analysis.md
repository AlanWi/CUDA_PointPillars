# CUDA-PointPillars 架构分析报告

## 1. 项目核心价值

### 解决的问题

激光雷达（LiDAR）3D 目标检测是自动驾驶感知栈的核心环节。基于深度学习的 PointPillars 算法虽然精度优秀，但端到端推理延迟在 GPU 上仍难以满足实时性要求（< 100ms）。本项目将 PointPillars 的完整推理管线**全部部署在 GPU 端**，包括预处理（体素化、特征生成）、TensorRT 神经网络推理、以及后处理（Anchor 解码 + NMS），实现了**无 CPU-GPU 数据搬运**的低延迟推理。

### 适用场景

| 场景 | 说明 |
|------|------|
| 自动驾驶车载计算 | Jetson Orin/Xavier 嵌入式平台实时检测车辆、行人、骑行者 |
| 路侧感知单元 | 路口/高速路侧激光雷达目标检测 |
| 机器人导航 | 移动机器人 3D 环境感知与避障 |
| 仿真测试 | 大规模 KITTI 数据集离线评测 |

### 性能指标

| 平台 | 单帧延迟 | 吞吐量 |
|------|----------|--------|
| Jetson Xavier NX | 24.19 ms | ~41 FPS |
| Jetson Orin | 11.18 ms | ~89 FPS |
| **RTX 4090** | **2.5 ms** | **~400 FPS** |

KITTI 验证集 moderate 难度 3D 检测精度：Car@R11 77.02%, Pedestrian@R11 51.65%, Cyclist@R11 62.24%。

---

## 2. 整体项目架构图

```mermaid
graph TB
    subgraph 应用层
        A["main.cpp<br/>Demo 应用程序<br/>加载10帧点云 + 循环推理 + 保存结果"]
    end

    subgraph 核心管线层
        B["PointPillar<br/>推理编排器<br/>管理内存+调度4阶段流水线"]
    end

    subgraph 预处理模块
        C["PreProcessCuda<br/>预处理调度器"]
        C1["generateVoxels<br/>CUDA Kernel<br/>点云 → 4通道体素"]
        C2["generateFeatures<br/>CUDA Kernel<br/>4通道 → 10通道特征"]
    end

    subgraph 模型推理模块
        D["TRT<br/>TensorRT 引擎封装<br/>Engine 构建/缓存/推理"]
        D1["PPScatterPlugin<br/>自定义 TRT 插件<br/>Pillar → 2D BEV 特征图"]
        D2["ONNX Backbone<br/>PointPillars 网络<br/>2D CNN + 检测头"]
    end

    subgraph 后处理模块
        E["PostProcessCuda<br/>后处理调度器"]
        E1["postprocess<br/>CUDA Kernel<br/>Anchor解码+方向分类"]
        E2["nms_cpu<br/>CPU NMS<br/>旋转框 NMS 去重"]
    end

    subgraph 基础设施层
        F1["CUDA 11.8<br/>并行计算框架"]
        F2["TensorRT 8.6<br/>推理优化引擎"]
        F3["cuDNN 8.9<br/>深度神经网络库"]
        F4["cuBLAS 11/12<br/>线性代数加速"]
    end

    subgraph 模型与数据
        G1["pointpillar.onnx<br/>预训练 ONNX 模型"]
        G2["params.h<br/>算法超参数<br/>Anchor/体素/阈值"]
        G3["KITTI .bin<br/>激光雷达点云"]
    end

    A --> B
    B --> C
    B --> D
    B --> E
    C --> C1
    C --> C2
    D --> D1
    D --> D2
    E --> E1
    E --> E2
    C1 --> F1
    D1 --> F1
    D2 --> F2
    D2 --> F3
    D1 --> F4
    D --> G1
    C --> G2
    E --> G2
    A --> G3
```

---

## 3. 核心模块划分

### 3.1 预处理模块 (PreProcessCuda)

**文件**: `src/preprocess.cpp` + `src/preprocess_kernels.cu`

**职责**: 将原始激光雷达点云转换为神经网络可接受的 10 通道 Pillar 特征

**包含 2 个 CUDA Kernel**:

| Kernel | 功能 | 输入 | 输出 |
|--------|------|------|------|
| `generateVoxels_random` | 点云 → 体素化（每线程一个点，atomicAdd 分配） | 点云数组 (N,4) | 体素网格 (H,W,32,4) |
| `generateBaseFeatures` | 筛选有效体素 + 输出索引信息 | 体素 mask + voxels | voxel_features, voxel_idxs, voxel_num |
| `generateFeatures` | 4通道 → 10通道（添加均值+偏移） | 4通道体素特征 | 10通道 Pillar 特征 |

**关键设计**:
- 点云范围: x∈[0, 69.12m], y∈[-39.68, 39.68m], z∈[-3, 1m]
- Pillar 尺寸: 0.16m × 0.16m，共 432×496 个 Pillar
- 每个 Pillar 最多保留 32 个点（不足补零）
- 10 通道特征: [x, y, z, intensity, x_mean, y_mean, z_mean, x_offset, y_offset, z_offset]

### 3.2 TensorRT 推理模块 (TRT)

**文件**: `src/pointpillar.cpp` (TRT 类)

**职责**: 封装 TensorRT 引擎的构建、序列化缓存、反序列化和推理

```mermaid
stateDiagram-v2
    [*] --> CheckCache: 启动
    CheckCache --> BuildEngine: .cache 不存在
    CheckCache --> LoadCache: .cache 存在
    BuildEngine --> ParseONNX: 解析 ONNX 模型
    ParseONNX --> ConfigBuilder: 设置 FP16/workspace
    ConfigBuilder --> Serialize: 序列化引擎
    Serialize --> [*]: 保存 .cache
    LoadCache --> Deserialize: 反序列化引擎
    Deserialize --> [*]: 就绪
```

**关键设计**:
- **引擎缓存**: 首次运行构建 TRT 引擎并序列化为 `.cache` 文件，后续直接加载（节省 ~5-10 秒编译时间）
- **FP16 优化**: ARM 平台 (Jetson) 自动启用 FP16，RTX 4090 使用 FP32
- **显式 Batch**: 使用 Explicit Batch 模式，batch_size 固定为 1

### 3.3 PPScatterPlugin 自定义插件

**文件**: `src/pillarScatter.cpp` + `src/pillarScatterKernels.cu`

**职责**: 在 TensorRT 推理图内部将 Pillar 特征（稀疏表示）散射到 2D BEV 特征图（密集表示），避免数据离开 GPU

**为什么需要自定义插件**: ONNX 标准算子不直接支持 "Pillar Scatter" 这一稀疏→密集的映射操作

| 接口 | 功能 |
|------|------|
| `supportsFormatCombination` | 支持 FP32 (LINEAR) 和 FP16 (HWC8) 格式 |
| `enqueue` | 调用 `pillarScatterFloatKernel` 或 `pillarScatterHalfKernel` |
| `getOutputDimensions` | 输出 (1, C, H, W) 4D 张量, C=64, H=496/2, W=432/2 |
| `configurePlugin` | 动态形状配置 |
| `serialize/deserialize` | 插件参数持久化 |

### 3.4 后处理模块 (PostProcessCuda)

**文件**: `src/postprocess.cpp` + `src/postprocess_kernels.cu`

**职责**: 将 TRT 网络输出的分类/回归/方向预测转换为 3D 检测框

**包含**:

| 组件 | 运行位置 | 功能 |
|------|----------|------|
| `postprocess_kernel` | GPU | Sigmoid 分类 + Anchor 解码 + 方向分类 + 阈值筛选 |
| `nms_cpu` | CPU | 基于旋转 IoU 的 NMS 去重 |

**关键算法**:
- **Anchor 解码**: 6 个 Anchor 模板 (Car/Pedestrian/Cyclist × 2 方向)
- **方向分类**: 每个 Anchor 有 2 个方向 bin (0°/90°)
- **损失函数**: 不使用，此项目为纯推理
- **NMS**: 旋转框交并比计算（多边形交点法），阈值 0.01

### 3.5 推理编排器 (PointPillar)

**文件**: `src/pointpillar.cpp` (PointPillar 类)

**职责**: 管理 GPU 显存分配，编排 4 阶段推理流水线

**GPU 显存布局**:

| Buffer | 大小 | 用途 |
|--------|------|------|
| voxel_features | 40000×32×4×4B = 20.48MB | 4通道体素特征 |
| voxel_num | 40000×4B = 160KB | 每个 Pillar 的点数 |
| voxel_idxs | 40000×4×4B = 640KB | Pillar 坐标 (y,x) |
| features_input | 40000×32×10×4B = 51.2MB | 10通道输入特征 |
| cls_output | 248×216×6×3×4B ≈ 3.8MB | 分类输出 |
| box_output | 248×216×6×7×4B ≈ 8.9MB | 回归输出 |
| dir_cls_output | 248×216×6×2×4B ≈ 2.5MB | 方向输出 |
| bndbox_output | ~100×9×4B ≈ 3.5KB | 最终检测框 |

### 3.6 参数配置模块 (Params)

**文件**: `include/params.h`

**职责**: 集中管理所有算法超参数

**关键参数**:

| 类别 | 参数 | 值 |
|------|------|-----|
| 检测范围 | X / Y / Z | [0, 69.12] / [-39.68, 39.68] / [-3, 3] |
| Pillar | 尺寸 / 最大点数 | 0.16×0.16×4 / 32 |
| 特征图 | num_feature_scatter | 64 |
| Anchor | 类别 / 尺寸 | Car(3.9,1.6,1.56) / Ped(0.8,0.6,1.73) / Cyc(1.76,0.6,1.73) |
| 后处理 | score_thresh / nms_thresh | 0.1 / 0.01 |
| BEV 网格 | grid_x / grid_y | 432 / 496 |

---

## 4. 模块关系图

### 4.1 编译期依赖关系

```mermaid
graph TD
    kernel.h --> params.h
    preprocess.h --> kernel.h
    postprocess.h --> kernel.h
    pillarScatter.h --> kernel.h
    pillarScatter.h --> NvInferPlugin.h
    pointpillar.h --> preprocess.h
    pointpillar.h --> postprocess.h
    main.cpp --> pointpillar.h
    main.cpp --> params.h

    preprocess_kernels.cu --> kernel.h
    postprocess_kernels.cu --> kernel.h
    pillarScatterKernels.cu --> kernel.h
    preprocess.cpp --> preprocess.h
    postprocess.cpp --> postprocess.h
    pillarScatter.cpp --> pillarScatter.h
    pointpillar.cpp --> pointpillar.h
```

### 4.2 运行时调用关系

```mermaid
sequenceDiagram
    participant Main as main.cpp
    participant PP as PointPillar
    participant Pre as PreProcessCuda
    participant TRT as TRT Engine
    participant PPS as PPScatterPlugin
    participant Post as PostProcessCuda
    participant GPU as CUDA GPU

    Main->>PP: new PointPillar(model, stream)
    PP->>Pre: new PreProcessCuda(stream)
    PP->>TRT: new TRT(model, stream)
    Note over TRT: parse ONNX / load cache
    PP->>Post: new PostProcessCuda(stream)
    Note over PP: 分配所有 GPU 显存

    loop 10 帧点云
        Main->>PP: doinfer(points, size, result)
        PP->>Pre: generateVoxels(points, ...)
        Pre->>GPU: generateVoxels_random_kernel
        Pre->>GPU: generateBaseFeatures_kernel
        PP->>Pre: generateFeatures(...)
        Pre->>GPU: generateFeatures_kernel
        PP->>TRT: doinfer(buffers)
        TRT->>PPS: pillarScatterKernel
        TRT->>GPU: CNN Backbone + Detection Heads
        PP->>Post: doPostprocessCuda(...)
        Post->>GPU: postprocess_kernel
        PP->>Main: result → nms_pred
    end
```

### 4.3 数据流拓扑

```mermaid
flowchart LR
    subgraph Input
        A["点云数据<br/>float* points<br/>(N, 4): x,y,z,intensity"]
    end

    subgraph Stage1[预处理 - 阶段1]
        B1["generateVoxels_random<br/>CUDA Kernel"]
        B2["体素网格<br/>(H,W,32,4)"]
        B3["generateBaseFeatures<br/>CUDA Kernel"]
        B4["4通道Pillar<br/>(K,32,4)<br/>+ voxel_idxs + voxel_num"]
    end

    subgraph Stage2[预处理 - 阶段2]
        C1["generateFeatures<br/>CUDA Kernel"]
        C2["10通道Pillar<br/>(K,32,10)<br/>x,y,z,I, mean_x,mean_y,mean_z, cx,cy,cz"]
    end

    subgraph Stage3[TensorRT 推理]
        D1["PPScatterPlugin<br/>Pillar → 2D BEV"]
        D2["BEV 特征图<br/>(1,64,248,216)"]
        D3["2D CNN Backbone<br/>特征提取"]
        D4["Detection Heads<br/>分类/回归/方向"]
        D5["cls_preds<br/>box_preds<br/>dir_cls_preds"]
    end

    subgraph Stage4[后处理]
        E1["postprocess_kernel<br/>GPU: Anchor解码+筛选"]
        E2["候选框<br/>(M, 9): x,y,z,w,l,h,yaw,cls,score"]
        E3["nms_cpu<br/>旋转框 IoU NMS"]
        E4["最终检测框<br/>std::vector&lt;Bndbox&gt;"]
    end

    A --> B1 --> B2 --> B3 --> B4
    B4 --> C1 --> C2
    C2 --> D1 --> D2 --> D3 --> D4 --> D5
    D5 --> E1 --> E2 --> E3 --> E4
```

---

## 5. 技术栈详解

### 5.1 CUDA (Compute Unified Device Architecture)

| 用途 | 说明 |
|------|------|
| 预处理 Kernel | 点云体素化（每线程一个点，并行度 > 18K 线程） |
| 特征生成 Kernel | 4→10 通道扩展，利用 warp shuffle 和共享内存 |
| 后处理 Kernel | Anchor 解码，每 BEV 网格位置并行处理 |
| PillarScatter Kernel | 稀疏→密集特征映射 |
| 显存管理 | `cudaMallocManaged` 统一内存，`cudaMemsetAsync` 异步清零 |

**关键优化**:
- `cudaMallocManaged` 替代手动 `cudaMemcpy`，简化内存管理
- `cudaStream_t` 异步流，kernel 启动与 CPU 逻辑重叠
- `atomicAdd`/`atomicExch` 处理体素化时的竞争条件

### 5.2 TensorRT 8.6

| 组件 | 功能 |
|------|------|
| `nvinfer1::createInferBuilder` | 构建推理引擎 |
| `nvonnxparser::createParser` | 解析 ONNX 模型文件 |
| `IExecutionContext::enqueueV2` | 异步执行推理 |
| `IPluginV2DynamicExt` | 自定义算子插件接口 |

**TensorRT 优化技术**:
- **层融合**: Conv + BN + ReLU 垂直融合
- **内存优化**: 层间张量复用，降低显存峰值
- **FP16 精度**: Jetson 平台使用 FP16，速度翻倍
- **Kernel 自动调优**: 为每种张量形状选择最优 CUDA kernel
- **引擎缓存**: 首次序列化后持久化到磁盘，避免重复编译

### 5.3 cuDNN 8.9

为 TensorRT 内的标准卷积、池化等操作提供高度优化的 CUDA 实现。TRT 内部自动调用，对应用层透明。

### 5.4 cuBLAS 11/12

提供矩阵乘法等基础线性代数运算的 GPU 加速，被 TensorRT builder 内部使用。
注：TensorRT 8.6.1 运行时通过 dlopen 动态加载 `libcublasLt.so.12` (CUDA 12)，
同时编译链接使用 `libcublas.so.11` (CUDA 11.8)，需要双版本共存。

### 5.5 ONNX (Open Neural Network Exchange)

| 用途 | 说明 |
|------|------|
| 模型交换格式 | 从 PyTorch/OpenPCDet 导出为 ONNX，供 TRT 解析 |
| ONNX GraphSurgeon | `simplifier_onnx.py` 裁剪预处理/后处理子图 |

### 5.6 OpenPCDet

训练框架，提供 PointPillars 预训练模型（KITTI 数据集）。在 `tool/exporter.py` 中将 PyTorch 模型导出为 ONNX。

---

## 6. 关键数据流

### 6.1 完整数据流（端到端）

```mermaid
flowchart TD
    subgraph 输入
        A["LiDAR 点云<br/>.bin 文件<br/>float32[N,4]"]
    end

    subgraph 阶段1_体素化["阶段1: 体素化 (GPU)"]
        B1["1. 点云→体素索引<br/>floor((x-x_min)/pillar_size)"]
        B2["2. 随机分配<br/>每 Pillar 最多 32 点<br/>atomicAdd 竞争写入"]
        B3["3. 生成有效 Pillar 列表<br/>mask 中 count>0 的位置"]
        B4["输出: voxel_features(K,32,4)<br/>voxel_idxs(K,4), voxel_num(K)"]
    end

    subgraph 阶段2_特征["阶段2: 特征扩展 (GPU)"]
        C1["4. 计算 Pillar 内点均值<br/>(x̄, ȳ, z̄)"]
        C2["5. 计算到 Pillar 中心偏移<br/>(cx, cy, cz)"]
        C3["6. 拼接 10 通道特征<br/>[x,y,z,I, x̄,ȳ,z̄, cx,cy,cz]"]
        B4["输出: features(K,32,10)"]
    end

    subgraph 阶段3_TRT["阶段3: TensorRT 推理 (GPU)"]
        D1["7. PillarScatter<br/>稀疏→密集 BEV(1,64,248,216)"]
        D2["8. 2D CNN Backbone<br/>特征金字塔提取"]
        D3["9. Detection Heads<br/>cls_preds: (248,216,18)<br/>box_preds: (248,216,42)<br/>dir_preds: (248,216,12)"]
    end

    subgraph 阶段4_后处理["阶段4: 后处理 (GPU+CPU)"]
        E1["10. Sigmoid → 类别置信度<br/>取 max 确定类别"]
        E2["11. Anchor 解码<br/>box_encoding → x,y,z,w,l,h,yaw"]
        E3["12. 方向分类校正<br/>dir_cls 确定 ±π/2"]
        E4["13. score>0.1 阈值过滤"]
        E5["14. CPU 端 NMS<br/>旋转框交并比≥0.01 则抑制"]
        E6["输出: nms_pred<br/>x,y,z,w,l,h,yaw,class,score"]
    end

    A --> B1 --> B2 --> B3 --> B4
    B4 --> C1 --> C2 --> C3
    C3 --> D1 --> D2 --> D3
    D3 --> E1 --> E2 --> E3 --> E4 --> E5 --> E6
```

### 6.2 Anchor 解码详解

模型输出的是相对于 Anchor 的偏移量（encoding），需要解码为真实世界的 3D 边界框：

```
x_pred = box_enc[0] * diagonal + x_anchor
y_pred = box_enc[1] * diagonal + y_anchor
z_pred = box_enc[2] * dza + z_anchor
w_pred = exp(box_enc[3]) * dxa
l_pred = exp(box_enc[4]) * dya
h_pred = exp(box_enc[5]) * dza
yaw_pred = box_enc[6] + ra ± π/2 (方向分类校正)
```

### 6.3 旋转框 NMS 详解

```mermaid
flowchart LR
    A["按 score 降序排列"] --> B["取最高分框为基准"]
    B --> C{"遍历剩余框<br/>计算旋转 IoU"}
    C -->|"IoU ≥ 0.01"| D["抑制该框"]
    C -->|"IoU < 0.01"| E["保留该框"]
    D --> C
    E --> C
    C -->|"遍历完成"| F["输出保留框"]
```

旋转 IoU 计算通过**多边形相交面积法**：将两个旋转框转为 4 边形，求 16 个交点 + 8 个角点，按极角排序后计算凸多边形面积。

---

## 7. 代码组织格式

### 目录结构

```
CUDA-PointPillars/
├── CMakeLists.txt                  # CMake 构建配置 (CUDA + TensorRT)
├── main.cpp                        # 入口: 加载数据 → 循环推理 → 保存结果
├── README.md
├── LICENSE
│
├── include/                        # 头文件
│   ├── params.h                    # 算法超参数 (PointPillars 论文配置)
│   ├── kernel.h                    # CUDA Kernel 函数声明 + 宏/常量
│   ├── pointpillar.h               # PointPillar + TRT 类声明
│   ├── preprocess.h                # PreProcessCuda 类声明
│   ├── postprocess.h               # Bndbox 结构体 + PostProcessCuda 类声明
│   └── pillarScatter.h             # PPScatterPlugin + Creator 声明
│
├── src/                            # 源代码
│   ├── pointpillar.cpp             # PointPillar 编排器 + TRT 引擎封装
│   ├── preprocess.cpp              # 预处理调度: generateVoxels + generateFeatures
│   ├── preprocess_kernels.cu       # 预处理 CUDA Kernels (3 个 kernel)
│   ├── postprocess.cpp             # 后处理调度: doPostprocessCuda + nms_cpu
│   ├── postprocess_kernels.cu      # 后处理 CUDA Kernel (1 个 kernel)
│   ├── pillarScatter.cpp           # TensorRT 自定义插件实现
│   └── pillarScatterKernels.cu     # PillarScatter CUDA Kernels (FP16/FP32)
│
├── model/                          # 模型文件 (git-lfs 管理)
│   └── pointpillar.onnx            # 预训练 ONNX 模型 (~19MB)
│
├── data/                           # 测试数据 (git-lfs 管理)
│   ├── 000000.bin ~ 000009.bin     # KITTI 点云 10 帧 (~300KB/帧)
│
├── tool/                           # 模型导出工具
│   ├── exporter.py                 # PyTorch → ONNX 导出脚本
│   ├── exporter_paramters.py       # 参数导出工具
│   ├── simplifier_onnx.py          # ONNX GraphSurgeon 图裁剪
│   ├── requirements.txt            # Python 依赖
│   └── cfgs/                       # OpenPCDet 训练配置
│
├── eval/                           # 评测工具
│   ├── kitti_format.py             # KITTI 格式转换
│   ├── kitti_util.py               # KITTI 工具函数
│   └── kitti-object-eval-python/   # KITTI 官方评测 (子模块)
│
├── OpenPCDet/                      # 训练框架 (子模块)
└── build/                          # 构建产物
    └── demo                        # 编译后的可执行文件
```

### 代码规模

| 文件 | 行数 | 语言 | 职责 |
|------|------|------|------|
| main.cpp | 204 | C++ | 应用入口 |
| pointpillar.cpp | 313 | C++ | 管线编排 + TRT 引擎 |
| preprocess.cpp | 122 | C++ | 预处理调度 |
| preprocess_kernels.cu | 312 | CUDA | 3 个预处理 Kernel |
| postprocess.cpp | 252 | C++ | 后处理调度 + CPU NMS |
| postprocess_kernels.cu | 160 | CUDA | 1 个后处理 Kernel |
| pillarScatter.cpp | 307 | C++ | TRT 插件实现 |
| pillarScatterKernels.cu | 127 | CUDA | 2 个 Scatter Kernel |
| pointpillar.h | 106 | C++ | TRT + PointPillar 声明 |
| params.h | 71 | C++ | 超参数配置 |
| kernel.h | 122 | C++ | Kernel 声明 |

---

## 8. 关键技术亮点

### 8.1 全 GPU 端推理

传统方法需要将中间数据拷贝回 CPU 再做后处理。本项目通过 `cudaMallocManaged` 统一内存和 `cudaStream_t` 异步流，实现数据全程驻留 GPU，**零 CPU-GPU 拷贝开销**。

### 8.2 TensorRT 自定义插件

ONNX 标准算子在 "Pillar Scatter"（稀疏 Pillar 特征 → 密集 BEV 特征图）场景下表达能力不足。项目通过实现 `IPluginV2DynamicExt` 接口，将 Pillar Scatter 作为原生 TRT 层嵌入推理图，避免模型拆分为多段执行。

### 8.3 引擎缓存机制

首次运行时 TensorRT 编译 ONNX → 优化 → 生成 CUDA kernel，耗时数十秒。项目将编译结果序列化为 `.cache` 文件，后续启动直接反序列化，实现**秒级加载**。

### 8.4 竞争条件处理

体素化时多个点可能落入同一 Pillar，使用 `atomicAdd` + `atomicExch` 进行无锁并发写入，保证最多 32 点/Pillar 的同时最大化 GPU 并行度。

### 8.5 Warp 级并行优化

`generateFeatures_kernel` 中每个 Warp (32 线程) 处理一个 Pillar，利用 `__shared__` 共享内存计算点均值，减少全局内存访问。

---

## 9. 如何扩展此项目

```mermaid
mindmap
  root((扩展方向))
    新模型
      替换 ONNX 模型
      CenterPoint
      SECOND
      VoxelNet
    新数据源
      ROS 实时点云
      摄像头+LiDAR融合
      多激光雷达
    精度提升
      标定参数注入
      多帧时序融合
      模型量化 INT8
    工程优化
      TensorRT 多流并发
      动态 batch
      GPU 内存池复用
    CICD
      单元测试
      性能回归测试
      Docker 部署
```
