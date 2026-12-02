# insta360-3DR

**一段 360° 视频，把真实房间变成可以漫游的 3D 场景。**

<p align="center">
  <img src="docs/assets/handheld-insta360-x5.jpg" width="24%" alt="手持 Insta360 X5 在室内拍摄的示意图">
  <img src="docs/src/recon_pipeline/fig/mesh_triptych_015.jpg" width="72%" alt="实验室重建结果，依次为 3DGS 渲染、三角网格和叠加碰撞体的网格">
</p>
<p align="center"><sub>左侧是拍摄示意图侧是项目实际输出，依次为 3DGS 渲染、三角网格和叠加了碰撞体的网格。</sub></p>

拿着 Insta360 X5 在房间里走一圈，把拍下的原始 `.insv` 视频交给项目。一条命令就能生成 **3DGS（3D Gaussian Splatting）场景**，你可以换个角度看看桌面，也可以把视线降到桌底。同时还会导出带真实尺度的**三角网格和碰撞体**，让虚拟机器人在 MuJoCo 或 Isaac Sim 里能碰到地面、墙和家具。

## 安装

在仓库根目录执行。已跑通的环境是 Ubuntu 22.04、Python 3.11 和 RTX 4080 SUPER（16 GB 显存）。MVS 和训练需要 NVIDIA GPU，运行目录和 MVS 临时文件需要预留数十 GB 空间，长视频需要更多空间。8k 30fps，3分钟左右的视频，重建一个10m*10m的房间，整个流程大概4-5小时左右。

准备 `uv`、NVIDIA 驱动、CUDA Toolkit、C++ 编译器和 Ninja。主环境固定使用 PyTorch 的 CUDA 12.8 构建，建议配套安装 CUDA 12.8 Toolkit。首次运行 3DGS 时，`gsplat` 会用 `nvcc` 编译 CUDA 扩展。若机器上有多套 Toolkit，将 `CUDA_HOME` 和 `PATH` 指向要使用的版本，例如：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

在 Ubuntu 上可用 `sudo apt install build-essential ninja-build libgl1 libglib2.0-0` 安装编译工具和系统图形库。两个 Python 环境分别安装：

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt

uv venv .venv-mvs --python 3.11
uv pip install --python .venv-mvs/bin/python -r requirements-mvs.txt
```

主环境的安装命令会同时从 PyPI 和 PyTorch 的 CUDA wheel 索引解析固定版本。主环境使用 CPU 版 `pycolmap` 做 SfM，MVS 环境使用 CUDA 版 `pycolmap` 做稠密重建。两者提供同名 Python 模块，需装在各自环境中。第一次运行遮罩阶段时，TorchVision 会下载 Mask R-CNN 权重。

```bash
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
.venv-mvs/bin/python -c 'import pycolmap; assert pycolmap.has_cuda'
```

## 运行

把原始视频放在 `insta360/` 下，或者将 `--video` 指向你本地的原始视频。每段新视频使用单独的 `--run` 目录。

```bash
.venv/bin/python -m recon.pipeline \
  --video insta360/my_capture.insv \
  --run runs/my_capture
```

默认使用 `configs/self_mask_selfie_stick.json` 遮住画面中的手和自拍杆。相机安装方式不同时，用 `--self-mask path/to/config.json` 传入对应的多边形配置。

- `--dry-run` 显示将运行的阶段和命令。
- `--skip people` 跳过多视图人物遮罩补全，仍保留逐帧的人物检测。`--skip mvs` 改用 SfM 点云初始化训练，此时可省去 `.venv-mvs`。
- `--skip floor`、`--skip ceiling` 分别去掉训练中的地面约束和天花板约束。天花板约束假设整个吊顶是一块水平面；斜顶、跌级吊顶或有横梁的房间应跳过。
- 中断后用相同的命令和运行目录续跑。`--from sim` 从仿真导出阶段重做，`--until mesh` 运行到 TSDF 网格阶段。各阶段的日志在 `runs/<name>/logs/`。

## 输出文件

以下路径相对于 `--run` 指定的目录。

| 路径 | 产物 |
| --- | --- |
| `gs/lab.ply`、`gs/lab.compressed.ply` | 3DGS 模型及压缩版 |
| `mesh/fused.ply` | 从最终 3DGS 深度融合得到的 TSDF 三角网格 |
| `mesh/lab_visual.obj`、`mesh/lab_visual.glb` | 仿真显示用的贴图网格 |
| `mesh/lab_collision.obj` | 由轴对齐盒组成的碰撞网格 |
| `mesh/lab.xml`、`mesh/lab.usd` | MuJoCo MJCF 和 USD 场景，含碰撞体 |
| `report.txt`、`report.json` | 位姿、重建与碰撞落球测试的检查结果 |

分享仿真结果时，可把整个 `mesh/` 目录打包，以保留场景引用的网格、材质和纹理。Git 只共享代码、配置和项目文档。原视频、本地环境和运行产物通过 `.gitignore` 排除，需要时另行传给协作者。

更多实现细节见 [重建流水线](docs/recon_pipeline.html) 与 [项目技术说明](docs/thesis_material.md)。
