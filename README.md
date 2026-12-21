# hetero-vo-demo

[![tests](https://github.com/AlexWUrobot/hetero-vo-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/AlexWUrobot/hetero-vo-demo/actions/workflows/tests.yml)

**Illustrative Python demo of two autonomous-driving patents:**

| Patent | Title | Demo |
|---|---|---|
| **US12315187B2** | Heterogeneous multi-threaded visual odometry in autonomous driving | [`demos/demo_vo_failover.py`](demos/demo_vo_failover.py) |
| **US12062202B2** | Visual localization against a prior map | [`demos/demo_visual_localization.py`](demos/demo_visual_localization.py) |

Both patents were filed on 2021-09-24 by Argo AI, LLC. The current assignee is Volkswagen Group of America Investments, LLC. The inventors are W. Shao, A. K. Jain, X. Xinjilefu, G. Pan and B. C. Byrne. The two patents share one technical description. 12315187 claims the visual-odometry engine and its use as a fallback. 12062202 claims localizing the vehicle by matching the visual-odometry point cloud to a prior map.

[English](#english) · [中文](#中文)

> **Disclaimer.** This repository is an independent, educational re-implementation of the
> ideas described in the public patent documents, written for a synthetic simulator. It is not
> affiliated with or endorsed by the patent owners, it is not the patented product, and it is
> not legal advice. The claim summaries below are paraphrased: read the official documents
> ([US12315187B2](https://patents.google.com/patent/US12315187B2/en),
> [US12062202B2](https://patents.google.com/patent/US12062202B2/en)) for the exact claim language.
> Commercial use of the patented methods may require a licence from the patent owner.

---

## English

### Quick start

```bash
pip install -r requirements.txt
python demos/demo_vo_failover.py            # US12315187B2  (~1 min)
python demos/demo_visual_localization.py    # US12062202B2  (~2 min)
python -m pytest -q                         # unit tests
```

The demos need no GPU and no dataset. A built-in ray-caster renders a textured street, with
building facades, parked "cars" and road texture, from the vehicle's cameras. The renderer
also gives the ground truth used to score the results. All outputs are written to `outputs/`.

### Innovation 1 — US12315187B2: heterogeneous multi-threaded visual odometry

**Problem.** An autonomous vehicle normally localizes itself with GNSS and a pre-loaded HD map.
If that guidance connection fails, the vehicle still has to know where it is, at least long
enough to get somewhere safe.

**What the patent proposes**

1. **Fail-over trigger (claim 1).** The on-board computer detects that the connection to the
   guidance system has failed. It then runs visual odometry and uses the resulting point cloud
   to drive the vehicle to a **safe shutdown area**.
2. **A direct, sparse visual-odometry pipeline:**
   image pyramid → seed points at the highest-gradient pixel of each block →
   coarse-to-fine photometric frame tracking (the "refined pose prior") →
   epipolar depth search for the seeds →
   promotion of converged seeds to scene points (Levenberg–Marquardt) → point cloud.
   It also includes keyframe selection from optical flow *f*, rotation-free flow *f_t* and
   exposure change *a*, a sliding keyframe window with marginalization, and inverse-depth
   parameterization for numerical stability.
3. **The key innovation: heterogeneous GPU/CPU split.** Massively parallel, per-pixel or
   per-seed work runs on the **GPU**: decoding, the pyramid, seed selection, frame tracking and
   seed tracking. Sequential, branch-heavy work that touches shared state runs on **CPU
   threads**: scene-point creation, keyframe management and the point cloud. The two halves run
   **concurrently**, which cuts latency. That matters when the camera is the only remaining
   localization source.

**How this demo maps to it**

```
camera frame ─► ACCELERATOR stream (hetero_vo/frontend.py, kernels.py)      CPU thread (hetero_vo/backend.py)
                decode · pyramid · gradients · seed selection
                coarse-to-fine LM tracking (SE3 + exposure) ─► refined pose ─┐
                epipolar seed search (inverse depth, SSD,      ─► seed       ├─► queue ─► seed→scene point (multi-view LM)
                uniqueness ratio, gradient/epipolar angle)        updates    │            keyframe create / marginalise
                keyframe metrics f, f_t, a                     ─────────────┘            outlier removal, point cloud
                          ▲                                                                   │
                          └───────────────────── map snapshot (lock) ◄────────────────────────┘
```

* `hetero_vo/kernels.py` holds the data-parallel kernels that the patent puts on the GPU. Here
  they run through OpenCV/NumPy. A CUDA build would swap this module for `cv2.cuda` or CuPy
  kernels without touching the pipeline.
* `hetero_vo/backend.py` runs as a real worker thread. The front-end never waits for it: it
  reads a lock-protected snapshot of the map.
* `hetero_vo/navigation.py` provides the guidance heartbeat watchdog, the safe-stop planner
  (it picks the nearest reachable pull-over bay) and a pure-pursuit controller. After the
  failure, the controller uses **only the visual-odometry pose**.

**Result** (`outputs/demo1_*`). Guidance drops at t = 3 s. The watchdog flags the failure
0.3 s later. The vehicle then drives **27 m on visual odometry alone** and stops
**inside the pull-over bay** with 8.9 cm of position error (0.33 % drift).
Running the CPU back-end concurrently hides almost all of its cost: the accelerator stream took
6.8 s and the CPU back-end 2.5 s, while the pipeline's wall time was 6.8 s
(the serial sum would be 9.3 s).
With `--sync`, which runs the back-end serially, the measured wall time is 9.0 s.
The concurrent pipeline is therefore about 24 % faster, with identical output.

![demo 1](outputs/demo1_trajectory.png)
![demo 1 camera](outputs/demo1_camera_points.png)

### Innovation 2 — US12062202B2: visual localization against a prior map

**Problem.** Visual odometry drifts, and it only knows the vehicle's motion *relative* to where
it started. To drive on an HD map, the vehicle needs its *absolute* pose in the map frame.

**What the patent proposes (claim 1 and dependents)**

1. Generate a **global point cloud** that represents **several point clouds**, one per camera.
   A bundling step projects the scene points of one cloud onto the keyframes of another,
   checks photometric error and detects duplicate points by projection proximity.
2. **Map the global point cloud onto prior map information** (a pre-built map). Dependent
   claims name ICP for this step.
3. Estimate position and orientation by combining on-board sensor information with the mapped
   cloud. A Kalman-style pose filter does this.
4. Receive an **initial pose estimate**, for example from sensors, and **re-map** the global
   cloud onto the prior map seeded with that estimate.

**How this demo maps to it** (`hetero_vo/localization.py`)

* Two cameras (front and front-left) each run the heterogeneous VO from demo 1. Both work in a
  local odometry frame whose place in the map is unknown. All the vehicle has is a coarse GNSS
  fix that is off by (2 m, −1.5 m, 4°).
* `bundle_point_clouds` builds the global point cloud in three steps. It first aligns the
  clouds rigidly to remove relative drift between the cameras. It then projects each camera's
  points into the other camera's keyframes and merges duplicates that land within 1.5 px at
  consistent depth. Finally it rejects points that are photometrically inconsistent with the
  other view.
* `icp_point_to_plane` maps the global cloud onto the prior map, which is sampled from the
  scene geometry. It uses coarse-to-fine correspondence gating and Huber weights. It also uses
  normal-space balancing: the few walls that face along the street are what pin down the
  along-street position, so each normal direction gets equal total weight.
* `PoseFilter` is a Kalman filter. It predicts with VO increments and updates with each
  map-matching result. The current filter estimate is the initial pose for the next match
  ("re-map using the initial pose estimate").

**Result** (`outputs/demo2_*`). The first map match cuts the error from about 2.5 m (the GNSS
fix) to about 1 cm. Over the whole run, the mean error after the first match is
**0.09 m**, compared with 2.06 m for VO placed with the GNSS fix (≈ 23× better).
The final yaw error is 0.5°, compared with 4.8°.

![demo 2](outputs/demo2_localization.png)

### Repository layout

```
hetero_vo/
  geometry.py      SE(3) helpers, camera mounting
  camera.py        pinhole model + pyramid intrinsics
  scene.py         procedural street, numpy ray-caster, prior-map sampler
  kernels.py       data-parallel "GPU" kernels (decode, pyramid, gradients, seeds, sampling)
  frontend.py      accelerator stream: frame tracking, seed tracking, keyframe metrics
  backend.py       CPU thread: seed→point LM, keyframes, marginalisation, outliers, cloud
  vo.py            HeterogeneousVO orchestrator (async or --sync)
  navigation.py    guidance watchdog, safe-stop planner, pure pursuit
  localization.py  cloud bundling, point-to-plane ICP, Kalman pose filter
demos/             the two patent demos
tests/             pytest unit tests
outputs/           figures + JSON summaries produced by the demos
```

### Simplifications compared with a production system

* The demo uses a synthetic renderer instead of real cameras. Camera exposure is reported by
  the "driver" (photometric calibration) rather than estimated blindly.
* The patent's joint windowed optimization of keyframe poses and depths (with First-Estimate
  Jacobians) is approximated here by a multi-view LM refinement of each new point's depth
  plus outlier removal. Monocular drift therefore grows faster than in a full bundle
  adjustment.
* "GPU" kernels run through OpenCV/NumPy on a separate stream. The point of the demo is the
  partitioning and the concurrency, not CUDA speed.

---

## 中文

### 快速开始

```bash
pip install -r requirements.txt
python demos/demo_vo_failover.py            # US12315187B2  (约 1 分钟)
python demos/demo_visual_localization.py    # US12062202B2  (约 2 分钟)
python -m pytest -q                         # 单元测试
```

运行无需 GPU，也无需数据集。内置的光线投射渲染器会从车载相机视角渲染一条带纹理的街道（建筑立面、路边停放的"车辆"、路面纹理），同时提供用于评估结果的真值。所有结果输出到 `outputs/`。

### 专利简介

两项专利均由 Argo AI, LLC 于 2021-09-24 提交，现权利人为 Volkswagen Group of America Investments, LLC。两者共用同一份技术说明书：US12315187B2 保护视觉里程计引擎本身及其作为后备定位手段的用法；US12062202B2 保护将视觉里程计点云与先验地图匹配以实现定位的方法。

### 创新点一：US12315187B2 异构多线程视觉里程计

**要解决的问题**：自动驾驶车辆通常依靠 GNSS 和预加载的高精地图来定位。一旦这条引导链路失效，车辆仍需知道自己的位置，至少要坚持到驶入安全地点为止。

**专利方案**

1. **故障切换（权利要求 1）**：车载计算机检测到与引导系统的连接失效后，启动视觉里程计，并利用生成的点云将车辆导航至**安全停车区域**。
2. **直接法稀疏视觉里程计流程**：构建图像金字塔 → 在每个图像块中选取梯度最大的像素作为种子点 → 由粗到精的光度误差帧跟踪（得到"精化位姿先验"）→ 对种子点做极线深度搜索 → 用 Levenberg–Marquardt 将收敛的种子点转化为场景点 → 生成点云。流程中还包括：根据光流 *f*、去旋转光流 *f_t* 和曝光变化 *a* 选取关键帧；关键帧滑动窗口与边缘化；采用逆深度参数化以保证数值稳定。
3. **核心创新：GPU/CPU 异构分工**。像素级、种子点级的大规模并行计算放在 **GPU** 上，包括解码、金字塔、种子点选取、帧跟踪和种子点跟踪；串行、分支多、需要读写共享状态的计算放在 **CPU 线程**上，包括场景点生成、关键帧管理和点云维护。两部分**并发执行**，从而降低延迟。在相机成为唯一定位来源时，这一点尤为重要。

**本示例中的对应实现**

* `hetero_vo/kernels.py`：专利中放在 GPU 上的数据并行算子。本示例用 OpenCV/NumPy 实现；换成 `cv2.cuda` 或 CuPy 时无需改动其余流程。
* `hetero_vo/frontend.py`：加速器流水线，负责帧跟踪、种子点极线搜索（逆深度、SSD、唯一性比值、梯度与极线夹角检验）和关键帧指标计算。
* `hetero_vo/backend.py`：一个真正的 CPU 工作线程，负责种子点→场景点（多视角 LM）、关键帧创建与边缘化、外点剔除和点云维护。前端不等待后端，只读取加锁保护的地图快照。
* `hetero_vo/navigation.py`：引导心跳看门狗、安全停车规划器（选择最近且可到达的停车湾）和纯追踪控制器。故障发生后，控制器**只使用视觉里程计位姿**。

**结果**（`outputs/demo1_*`）：t = 3 s 时引导信号中断，看门狗在 0.3 s 后检测到故障。车辆随后**仅凭视觉里程计行驶 27 m**，并**停在停车湾内**，位置误差 8.9 cm（漂移 0.33 %）。CPU 后端与前端并发执行，其耗时几乎被完全隐藏：加速器流水线耗时 6.8 s，CPU 后端耗时 2.5 s，整条流水线的实际耗时为 6.8 s（串行执行则需 9.3 s）。用 `--sync` 串行运行时实测耗时 9.0 s，即并发流水线快约 24%，结果完全相同。

### 创新点二：US12062202B2 基于先验地图的视觉定位

**要解决的问题**：视觉里程计会漂移，而且只知道车辆*相对于*起点的运动。要在高精地图上行驶，车辆需要知道自己在地图坐标系中的*绝对*位姿。

**专利方案（权利要求 1 及从属权利要求）**

1. 生成代表**多个点云**（每个相机一个）的**全局点云**。融合步骤把一个点云的场景点投影到另一个点云的关键帧上，检验光度误差，并根据投影距离识别重复点。
2. 将全局点云**匹配到先验地图**（预先构建的地图）上。从属权利要求指明使用 ICP。
3. 结合车载传感器信息与匹配结果估计位置和朝向，由类卡尔曼位姿滤波器完成。
4. 接收**初始位姿估计**（例如来自传感器），并以此为初值把全局点云**重新匹配**到先验地图上。

**本示例中的对应实现**（`hetero_vo/localization.py`）

* 前视和左前视两个相机各自运行示例一中的异构视觉里程计，都在一个局部里程计坐标系中工作，这个坐标系在地图中的位置未知。车辆只有一个偏差为 (2 m, −1.5 m, 4°) 的粗略 GNSS 定位。
* `bundle_point_clouds` 分三步生成全局点云：先对各点云做刚性对齐，消除相机之间的相对漂移；再把每个相机的点投影到另一个相机的关键帧中，将投影距离在 1.5 px 以内且深度一致的点作为重复点合并；最后剔除与另一视角光度不一致的点。
* `icp_point_to_plane`：将全局点云匹配到先验地图（由场景几何采样得到）上，采用由粗到精的对应点距离门限和 Huber 权重，并做法向空间均衡。街道上少数垂直于行驶方向的墙面决定了沿街方向的定位精度，因此让每个法向方向获得相同的总权重。
* `PoseFilter`：卡尔曼滤波器，用视觉里程计增量做预测，用每次地图匹配的结果做更新。当前滤波估计作为下一次匹配的初始位姿（即"用初始位姿估计重新匹配"）。

**结果**（`outputs/demo2_*`）：第一次地图匹配就把误差从约 2.5 m（GNSS 定位）降到约 1 cm。在整个运行过程中，首次匹配之后的平均误差为 **0.09 m**，而用 GNSS 初值放置视觉里程计时为 2.06 m（约提升 23 倍）。最终航向误差为 0.5°，对比 4.8°。

### 与量产系统相比的简化

* 示例使用合成渲染器代替真实相机；相机曝光由"驱动"给出（光度标定），而不是盲估计。
* 专利中对关键帧位姿和深度做联合窗口优化（含 First-Estimate Jacobian），本示例用"新点的多视角 LM 深度精化 + 外点剔除"近似实现，因此单目漂移比完整的光束法平差更快。
* "GPU"算子在独立的流水线上通过 OpenCV/NumPy 运行。本示例展示的重点是计算的划分与并发，而不是 CUDA 的速度。

> **免责声明**：本仓库根据公开的专利文献独立实现，仅用于教学演示，运行于合成仿真环境；与专利权人无任何关联，也不构成法律意见。权利要求的描述为意译，确切措辞请以官方文本为准。商业使用专利方法可能需要获得专利权人的许可。

## License

MIT for the code in this repository. This licence does not grant any rights under the patents
discussed above.
