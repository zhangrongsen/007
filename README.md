# 前哨站旋转状态估计 (Outpost Rotation Estimation)

基于 OpenCV + Eigen 的视觉里程计项目：从单目视频中检测机器人「前哨站」装甲板，通过 PnP 解算装甲板在相机坐标系下的位姿，用一维卡尔曼滤波平滑距离，再用 Levenberg–Marquardt 非线性拟合前哨站的旋转中心、旋转轴、相位与角速度，实时输出旋转状态。

> 面向RoboMaster类自瞄/状态估计场景的前哨站旋转建模与验证工程。

## 目录

- [功能特性](#功能特性)
- [算法流程](#算法流程)
- [项目结构](#项目结构)
- [环境依赖](#环境依赖)
- [编译方法](#编译方法)
- [运行说明](#运行说明)
- [模块详解](#模块详解)
- [参数与阈值](#参数与阈值)
- [输出说明](#输出说明)
- [注意事项](#注意事项)
- [许可](#许可)

## 功能特性

- **装甲板检测**：HSV 颜色阈值分割灯条 → 轮廓筛选 → `minAreaRect` 拟合 → 灯条配对。
- **位姿解算**：4 点共面 PnP（`SOLVEPNP_IPPE` / `SOLVEPNP_ITERATIVE`），输出 `tvec` 与重投影误差。
- **距离滤波**：每块板独立的一维卡尔曼滤波，抑制观测噪声。
- **旋转建模**：8 参数模型 `(C, axis, theta0, omega)`，用 Eigen `LevenbergMarquardt` 数值求导拟合。
- **双假设地图选择**：初始化阶段并行拟合两套相位映射（MapA / MapB），按 RMSE 择优锁定，解决 120° 相位歧义。
- **状态机**：`VALID / INITIALIZING / NO_OBSERVATION` 等多状态输出，含角度解卷绕与角速度限幅。
- **可视化**：OpenCV 窗口实时叠加原始/滤波距离、旋转中心、相位与角速度。
- **仿真测试**：独立的 `filter_test` 程序，用阶跃 + 正弦噪声验证滤波器 MAE 与阶跃延迟。

## 算法流程

```
视频帧
  │
  ├─ ArmorDetector::detect
  │     ├─ findLights         HSV 阈值 → 轮廓 → 最小外接矩形
  │     └─ matchArmor         灯条配对 → solvePnP → 重投影误差
  │            └─ 输出 vector<ArmorObservation>
  │
  ├─ OutpostEstimator::update
  │     ├─ associatePlates    按轴向偏移 / 相位预测分配 PlateID
  │     ├─ OneDimKF           每板距离滤波
  │     ├─ 初始化: runDualMapFitting  → checkInitConditions (选 Map)
  │     └─ 收敛后: runSingleMapFitting → updateThetaAndOmega
  │            └─ 输出 OutpostState
  │
  └─ 可视化叠加 → imshow
```

## 项目结构

| 文件 | 说明 |
| --- | --- |
| `main.cpp` | 主程序：读取视频、组织检测/估计/可视化循环 |
| `armor_detector.hpp` / `.cpp` | 灯条检测与装甲板配对、PnP 解算 |
| `outpost_model.hpp` | 相机参数、几何常量、板号/状态枚举、数据结构定义 |
| `outpost_estimator.hpp` | 旋转状态估计核心：LM 拟合、双地图选择、状态机 |
| `pnp_solver.hpp` | 独立 PnP 封装（IPPE）+ 质量筛选阈值 |
| `one_dim_kf.hpp` | 底层一维静态卡尔曼滤波实现 |
| `distance_filter.hpp` | 带时间戳的滤波封装（仅测试用） |
| `csv_writer.hpp` | 测试 CSV 表头输出 |
| `filter_test.cpp` | 滤波器独立仿真测试程序 |
| `CMakeLists.txt` | 构建脚本（生成 `detector` 与 `filter_test` 两个目标） |
| `outpost.avi` | 示例输入视频（需自备，路径见 `main.cpp`） |

## 环境依赖

- **编译器**：支持 C++17 的编译器（MSVC / GCC / Clang）
- **CMake**：≥ 3.10
- **OpenCV**：≥ 4.x（用到 `solvePnP`、`minAreaRect`、`projectPoints` 等）
- **Eigen**：3.3+（含 `unsupported` 模块中的 `NumericalDiff` / `NonLinearOptimization`）

## 编译方法

`CMakeLists.txt` 中的 OpenCV 与 Eigen 路径为本地绝对路径，请按你的机器修改：

```cmake
# OpenCV 本地路径
set(OpenCV_DIR "E:/opencv4.5.2/opencv/build/x64/vc15/lib")
# Eigen 本地路径
set(EIGEN_ROOT "E:/eigen-3.4.0")
```

编译：

```bash
cmake -S . -B build
cmake --build build --config Release
```

生成两个可执行文件：

- `detector`：主程序（视频演示）
- `filter_test`：滤波器仿真测试

## 运行说明

**主程序**（先修改 `main.cpp` 中的视频路径与相机内参）：

```cpp
cv::VideoCapture cap(R"(D:/opencv007/outpost.avi)");
```

```bash
./build/detector
```

- 窗口标题：`outpost viewer`
- 按 `q` 或 `Esc` 退出

**滤波器测试**：

```bash
./build/filter_test
```

输出 `filter_test.csv` 并在控制台打印 MAE 与阶跃延迟。

## 模块详解

### ArmorDetector（`armor_detector`）
- `findLights`：BGR→HSV，`inRange` 提取红色灯条，轮廓面积 > 10 才保留。
- `matchArmor`：两灯条高度差 `dy ≤ 25px`、水平间距 `dx ≥ 15px` 视为同一装甲；取 4 角点做 `solvePnP`，并计算平均重投影误差 `reproj_err_px`。

### OutpostEstimator（`outpost_estimator`）
- 参数向量 8 维：`[Cx,Cy,Cz, ax,ay,az, theta0, omega]`。
- `OutpostFunctor`：按板号的轴向偏移 `h_i` 与相位偏移 `delta` 构造预测点，输出 3×N 残差。
- **初始化**：`runDualMapFitting` 对 MapA/MapB 各拟合一次，`checkInitConditions` 用 MIDDLE 板计数 ≥5、时间跨度 ≥0.2s 判定可初始化，并按 RMSE 选优。
- **收敛后**：`runSingleMapFitting` 在历史窗口上滚动重拟合，`omega` 限幅到 `[0.5, 4.0] rad/s`。
- **角度处理**：`normalizeAngle` / `fmod` 做 ±π 解卷绕，保证 `theta` 连续。

### PnPSolver（`pnp_solver`）
- `solve`：`SOLVEPNP_IPPE`，深度 `z < 0.01` 直接判废。
- `qualityCheck`：重投影误差 ≤ 2.5px，深度 ∈ [0.3, 8.0] m。

### OneDimKF（`one_dim_kf`）
- 状态 `x`（距离），`predict` 膨胀协方差 `P += Q`，`update` 标准卡尔曼增益。
- 默认 `Q=1e-4, R=0.01`，可用 `filter_test` 整定。

## 参数与阈值

| 参数 | 值 | 位置 | 含义 |
| --- | --- | --- | --- |
| `PLATE_W / PLATE_H` | 0.135 / 0.056 m | `outpost_model.hpp` | 装甲板尺寸 |
| `ROT_RADIUS` | 0.275 m | `outpost_model.hpp` | 旋转半径 |
| `AXIAL_OFFSET_*` | ±0.102 / 0 m | `outpost_model.hpp` | 三块板轴向偏移 |
| `MAX_REPROJ` | 2.5 px | `pnp_solver.hpp` | 重投影误差上限 |
| `MIN/MAX_DEPTH` | 0.3 / 8.0 m | `pnp_solver.hpp` | 有效深度范围 |
| `OMEGA_MIN/MAX` | 0.5 / 4.0 rad/s | `outpost_estimator.hpp` | 角速度限幅 |
| `MAX_HISTORY` | 300 | `outpost_estimator.hpp` | 拟合历史窗口长度 |

## 输出说明

**控制台**：每帧打印帧号、时间、各板原始/滤波距离；初始化阶段打印双地图 RMSE；收敛后打印旋转中心与角速度。

**可视化**：
- 蓝圈 + `raw/filt`：装甲板中心投影与距离
- 红圈：旋转中心
- 左上绿字：`theta` 与 `w`
- 状态字：`INITIALIZING` / `NO_OBSERVATION`

**CSV**（`filter_test`）：`n, t, ref, obs, filtered`。

## 注意事项

- `CMakeLists.txt` 的 OpenCV/Eigen 路径与 `main.cpp` 的视频路径、相机内参 `CAM_K/CAM_D` 均为示例值，请按实际设备修改。
- 内参在 `outpost_model.hpp`（`CAM_K/CAM_D`）与 `main.cpp` 中各有一份，`main.cpp` 里目前用的是简化内参，正式使用时请统一。
- 灯条颜色阈值（红色 HSV）需按现场光照调整。
- 本项目仅用于学习/竞赛验证，输入视频 `outpost.avi` 需自行提供。

## 许可

建议按需添加开源许可证（如 MIT）。若未添加，默认保留所有权利。