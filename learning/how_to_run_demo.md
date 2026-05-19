# CUDA-PointPillars Demo 跑通流程

## 环境信息

| 项目 | 版本 |
|------|------|
| OS | Ubuntu 20.04.6 LTS (Focal Fossa) |
| 架构 | x86_64 |
| GPU | NVIDIA GeForce RTX 4090 (SM 8.9, 24GB) |
| Driver | 535.183.01 (CUDA 12.2) |
| CUDA Toolkit | 11.8.89 (编译用) |
| TensorRT | 8.6.1.6 (for CUDA 11.8) |
| cuBLAS Runtime | 11.11.3.6 + 12.6.4.1 (运行时双版本) |
| cuDNN | 8.9.7.29 |
| gcc | 9.4.0 |
| cmake | 3.16.3 |

## 整体流程

```mermaid
flowchart TD
    A[克隆项目] --> B[安装系统依赖]
    B --> C[修改 CMakeLists.txt<br/>适配 x86_64 + RTX 4090]
    C --> D[cmake 配置]
    D --> E[make 编译]
    E --> F[git lfs pull<br/>拉取模型和数据]
    F --> G[设置 LD_LIBRARY_PATH]
    G --> H[运行 ./demo]
```

## 推理流水线

```mermaid
flowchart LR
    subgraph Input
        A[KITTI 点云<br/>.bin 文件]
    end

    subgraph Preprocess
        B[GenerateVoxels<br/>点云 → 4通道体素]
        C[GenerateFeatures<br/>4通道 → 10通道特征]
    end

    subgraph Inference
        D[TensorRT Engine<br/>ONNX 模型推理]
    end

    subgraph Postprocess
        E[NMS + 解析<br/>3D BBox + 类别 + 方向]
    end

    subgraph Output
        F[检测框<br/>x y z w l h yaw class score]
    end

    A --> B --> C --> D --> E --> F
```

## 详细步骤

### 1. 安装系统依赖

#### 1.1 安装 CUDA 运行库

系统已安装 CUDA 11.8 于 `/usr/local/cuda-11.8`，同时需安装 CUDA 12 cuBLAS 运行时库（TensorRT 8.6.1 内部 dlopen 需要）：

```bash
# CUDA 12 cuBLAS（TensorRT 运行时依赖 libcublasLt.so.12）
sudo apt-get install -y libcublas-12-6
```

#### 1.2 安装 TensorRT 8.6.1

```bash
sudo apt-get install -y \
  libnvinfer8=8.6.1.6-1+cuda11.8 \
  libnvinfer-dev=8.6.1.6-1+cuda11.8 \
  libnvinfer-headers-dev=8.6.1.6-1+cuda11.8 \
  libnvonnxparsers8=8.6.1.6-1+cuda11.8 \
  libnvonnxparsers-dev=8.6.1.6-1+cuda11.8 \
  libnvinfer-plugin8=8.6.1.6-1+cuda11.8 \
  libnvinfer-plugin-dev=8.6.1.6-1+cuda11.8 \
  libnvinfer-headers-plugin-dev=8.6.1.6-1+cuda11.8
```

#### 1.3 安装 git-lfs

```bash
sudo apt-get install -y git-lfs
git lfs install
```

### 2. 修改 CMakeLists.txt

原始 CMakeLists.txt 为 Jetson (aarch64) 硬编码，需要按以下方式修改：

#### 2.1 更新 GPU 架构列表

移除老旧 SM 架构，添加 RTX 4090 对应的 SM 89：

```diff
- set( SMS 30 32 35 37 50 52 53 60 61 62 70 72 75 87)
+ set( SMS 60 61 62 70 72 75 80 86 87 89)
- set(HIGHEST_SM 87)
+ set(HIGHEST_SM 89)
```

#### 2.2 移除 aarch64 专用编译/链接标志

```diff
- set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS}
-     -ccbin ${CMAKE_CXX_COMPILER}
-     -Xcompiler -DWIN_INTERFACE_CUSTOM
-     -Xcompiler -I/usr/aarch64-linux-gnu/include/
-     -Xlinker -lsocket
-     -Xlinker -rpath=/usr/lib/aarch64-linux-gnu/
-     -Xlinker -rpath=/usr/aarch64-linux-gnu/lib/
-     -Xlinker -L/usr/lib/aarch64-linux-gnu/
-     -Xlinker -L/usr/aarch64-linux-gnu/lib/
- )
+ set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS}
+     -ccbin ${CMAKE_CXX_COMPILER}
+     -Xcompiler -DWIN_INTERFACE_CUSTOM
+ )
```

#### 2.3 修正 TensorRT 路径

```diff
- set(TENSORRT_INCLUDE_DIRS /usr/include/aarch64-linux-gnu/)
- set(TENSORRT_LIBRARY_DIRS /usr/lib/aarch64-linux-gnu/)
+ set(TENSORRT_INCLUDE_DIRS /usr/include/x86_64-linux-gnu/)
+ set(TENSORRT_LIBRARY_DIRS /usr/lib/x86_64-linux-gnu/)
```

```diff
  link_directories(
-     ${TENSORRT_LIBRARY_DIRS}
-     /usr/lib/aarch64-linux-gnu
-     /usr/aarch64-linux-gnu/lib/
+     ${TENSORRT_LIBRARY_DIRS}
  )
```

### 3. 编译

```bash
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

编译产物为 `build/demo`。

### 4. 拉取 LFS 大文件

模型文件 (`pointpillar.onnx`) 和数据文件 (`data/*.bin`) 使用 git-lfs 管理，需单独拉取：

```bash
cd /path/to/CUDA-PointPillars
git lfs pull
```

### 5. 运行 Demo

```bash
cd build
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:/usr/local/cuda-12.6/targets/x86_64-linux/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
./demo
```

> **注意**: 必须同时包含 CUDA 11.8 和 CUDA 12.6 的库路径。编译使用 CUDA 11.8，但 TensorRT 8.6.1 运行时内部会 dlopen `libcublasLt.so.12`（来自 CUDA 12）。

### 6. 输出

检测结果保存在 `eval/kitti/object/pred_velo/` 目录下，每帧一个 `.txt` 文件，格式为：

```
x y z w l h yaw class score
```

## 运行时性能 (RTX 4090)

```mermaid
gantt
    title 单帧推理耗时分析 (RTX 4090)
    axisFormat %S ms
    section GenerateVoxels
        GPU体素化       :0.014ms, 0, 14
    section GenerateFeatures
        特征扩展         :0.010ms, 14, 24
    section TRT Inference
        TensorRT推理    :2.3ms, 24, 2324
    section Postprocess
        NMS+解析        :0.2ms, 2324, 2524
```

| 阶段 | 耗时 (ms) | 占比 |
|------|-----------|------|
| GenerateVoxels | 0.014 | 0.6% |
| GenerateFeatures | 0.010 | 0.4% |
| TRT Inference | 2.30 | 91.0% |
| Postprocessing | 0.20 | 8.0% |
| **Total** | **~2.5** | **100%** |

对比官方 Jetson 数据（README）：

| 平台 | 耗时 |
|------|------|
| Jetson Xavier | 24.19ms |
| Jetson Orin | 11.18ms |
| **RTX 4090** | **2.5ms** |

## 依赖关系图

```mermaid
flowchart TD
    subgraph 系统级
        A[CUDA 11.8 Toolkit<br/>编译 nvcc + 头文件]
        B[CUDA 12.6 libcublas<br/>运行时 dlopen 需求]
        C[TensorRT 8.6.1<br/>libnvinfer + libnvonnxparser]
        D[cuDNN 8.9.7]
    end

    subgraph 项目资源
        E[pointpillar.onnx<br/>预训练模型 19MB]
        F[KITTI 点云<br/>10帧 .bin]
    end

    subgraph 编译
        G[src/*.cu<br/>CUDA 预处理/后处理 kernel]
        H[src/*.cpp<br/>C++ 推理管线]
    end

    A --> G
    C --> H
    G --> I[demo 可执行文件]
    H --> I

    B --> I
    C --> I
    D --> C

    E --> I
    F --> I
```

## 常见问题

### Q1: `Could not load library libcublasLt.so.12`

TensorRT 8.6.1 内部使用 dlopen 加载 CUDA 12 cuBLAS。需安装 `libcublas-12-6` 并将其路径加入 `LD_LIBRARY_PATH`。

### Q2: `Failed to parse ONNX model from file`

模型文件是 git-lfs 指针（133 字节）而非实际模型。执行 `git lfs pull` 拉取真实文件（19MB）。

### Q3: `nvcc fatal: Unsupported gpu architecture 'compute_89'`

CUDA 11.8 支持 SM 89（Ada Lovelace）。如果遇到此错误，检查 PATH 中的 nvcc 是否为 11.8 版本而非更旧的 10.1。

### Q4: 首帧耗时高（~118ms）

首次推理包含 CUDA kernel JIT 编译和 TensorRT engine 构建开销。后续帧正常运行于 ~2.5ms。
