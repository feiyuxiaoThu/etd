# Foxglove Studio 可视化开发需求与工程建议（L4 牵引半挂 OT-MPC）

本文档面向基于 `etd`（`v1.1-truck-otmpc`）实车回灌产出的 **Foxglove Studio** 离线可视化工具开发，配套轻量示例数据已提交至 [`examples/foxglove_sample_113400/`](../examples/foxglove_sample_113400/)（密集车流切片 `20261214113400` 的 20 秒 164 帧完整输出）。

---

## 1. 配套示例数据清单（`examples/foxglove_sample_113400/`）

| 文件名 | 大小 | 内容说明 |
|---|---:|---|
| `otmpc_113400_20s.ad.record` | 1.6 MB | GaeaRT `mainboard` 实车回灌录制包（164 帧），含 `/hirain/otmpc/planning/trajectory`（ENU 81 点 `ADCTrajectory`）与 `/hirain/otmpc/planner/trajectories`（`base_link` 40 点 `PlannerModelResult`） |
| `diag_113400_pred.csv` | 15 KB | 开启车端神经网络预测（`agent_prediction_debug`）后的逐帧 C++ 诊断日志（164 帧） |
| `diag_113400_cv.csv` | 15 KB | 同切片纯等速外推（CV-Only）对照组的逐帧 C++ 诊断日志（164 帧） |
| `truck_20261214_profile.json` | 2.8 KB | 72 分钟全 KPI 路线速度分布、RK4 挂车校验误差与 Top-10 高难弯道切片索引 |

> 注：原始全量 `ad.record`（单切片约 1.3 GB）存放于宿主机 `/data/datasets/AD_Datasets/HR/truck_20261214/<slice>/ad.record`，不在 Git 仓库内；开发阶段可先用 `otmpc_113400_20s.ad.record` + `diag_113400_pred.csv` 跑通解析与画图，再与宿主机原包合并生成完整 `.mcap`。

---

## 2. 推荐技术路线：离线 `.mcap` 转换器（JSON Schema）

- **强烈建议采用离线转 `.mcap`**（而非实时 WebSocket Bridge）：支持自由拖动时间轴、单帧步进、按异常峰值跳转，且 `.mcap` 文件可直接发给团队复现。
- **零 `.proto` 编译方案**：使用 Python `cyber_record` + `mcap` 写入标准 JSON 编码的 Foxglove Schema：
  - `foxglove.FrameTransform`（`map -> base_link` TF）
  - `foxglove.SceneUpdate`（3D 车头/挂车/Ghost Trailer/OBB/轨迹线/走廊带）
  - 普通 JSON Topic（`/diag/otmpc`，直接灌入 `diag_*.csv` 各列供 Plot Panel 零配置画曲线）

---

## 3. 坐标系与 49t 牵引半挂精确几何（防踩坑必读）

### 3.1 TF 树（仅 2 个 Frame）
- `map`（ENU 世界系）→ `base_link`（自车车头后轴中心）：
  - 位姿取自 `GlobalPose.position_enu.{x, y, z}`；
  - **航向角避坑**：`GlobalPose.heading` 为**度数**，计算 TF 四元数必须优先用 `GlobalPose.orientation`（或先 `radians(heading)`）。
- **按源坐标系原样发布，由 Foxglove 自动变换**：
  - `frame_id = "map"`：`/hirain/otmpc/planning/trajectory`、`/hirain/planning/main_trajectory`、`/hirain/planning/redundency_trajectory`（均为 `ADCTrajectory` ENU）与 `agent_prediction_debug`；
  - `frame_id = "base_link"`：`/hirain/perception/lidar_tracking_obstacles`、`/hirain/perception/corrected_route_line`、上游 `PlannerModelResult`、自车双体模型；
- **3D Panel 推荐设置**：`Display Frame = map`，`Follow Frame = base_link`。

### 3.2 实车 `robotruck` 几何中心公式（`base_link` 系）
基于实车 `vehicle_param.yaml`（[robotruck_vehicle_param.yaml](../cpp/adapters/gaeart/conf/robotruck_vehicle_param.yaml)）：
- **车头长方体**（`L=7.50 m, W=3.056 m, H=3.30 m`，后悬 `1.504 m`）：
  - 几何中心：`x_trc = 7.50 / 2 - 1.504 = +2.246 m`，`y_trc = 0.0 m`。
- **牵引销（第五轮）**：位于车头后轴**前方 `0.326 m`**（`x_hitch = +0.326 m, y_hitch = 0.0 m`）。
- **13m 挂车长方体**（`L=13.00 m, W=2.55 m, H=3.80 m`，轴距 `8.095 m`，后悬 `3.55 m`）：
  - 尾部距牵引销 `11.645 m`，前端距牵引销 `1.355 m`，几何中心在牵引销沿挂车朝向 `yaw2 = -hitch_rad` 后退 **`5.145 m`** 处：
    ```python
    cx_trl = 0.326 - 5.145 * math.cos(yaw2)
    cy_trl = 0.0   - 5.145 * math.sin(yaw2)
    ```
- **他车预测对齐避坑**：`agent_prediction_debug.future_tracklet` 需做 `t=0` 相对位移锚定（`obs_t0 + R * (ft[t] - ft[0])`），消除约 `1.29 m` 的延时/参考点偏置。

---

## 4. 核心图层与 Panel 需求

### 4.1 3D Panel 必做 5 个图层（独立 `entity_id` / Topic，支持一键开关）
1. **自车 49t 双体模型**：车头 + 牵引销 + 13m 挂车（实时按 `hitch_deg` 旋转），可选叠加 8 个碰撞包络圆。
2. **4 路轨迹同屏叠图**：
   - 灰虚线：一段式 Diffusion 原始轨迹（`/hirain/planner/trajectories`）
   - 浅蓝虚线：两段式 GuardModel 原始轨迹（`/hirain/flowdrive/planner/trajectories`）
   - 橙色实线：现有 iLQR 输出（`/hirain/planning/main_trajectory` / `redundency_trajectory`）
   - **亮绿粗实线**：**OT-MPC 输出**（`/hirain/otmpc/planning/trajectory`）
3. **Ghost Trailer（挂车未来扫掠鬼影 — 最具说服力的对比图层）**：
   - 在 `t = 1s / 2s / 3s / 4s` 分别画出半透明绿色（OT-MPC）与半透明橙色（iLQR）13m 挂车轮廓。
4. **障碍物 OBB + 预测对比**：
   - 真实障碍物 3D 框 + 速度箭头；同车叠画 **CV 红色虚线** vs **车端神经网络预测蓝色实线**。
5. **道路几何**：`corrected_route_line.center_line` 白色折线 + `±3.25 m` 半透明走廊带。

### 4.2 Plot Panel 4 组关键曲线（直接读取 `/diag/otmpc`）
1. **安全间隙**：`trl_gap_m`（13m 挂车）、`trc_gap_m`（车头），参考线 `0.0 m` 与 `0.5 m`。
2. **挂车铰接角**：`hitch_deg`、`max_hitch_deg`（对比原始 LiDAR 野值尖峰，红线 `±65°`）。
3. **舒适度（对齐 `safety_manager` 红线）**：`max_alat`（红线 `2.0 m/s²`）、`max_dkappa`（红线 `0.025 m⁻¹`）、`v0`、`path_len_m`。
4. **实时性与预测差异**：`elapsed_ms`、`mrm`、`pred_matched`、`pred_vs_cv_max_dev_m`（点击曲线尖峰可直接联动 3D 跳帧排查）。

---

## 5. 建议 3 步敏捷迭代计划

1. **Iter 1（骨架闭环）**：`map -> base_link` TF + 自车双体 + 障碍物 OBB + 4 路轨迹线 + `/diag/otmpc` Plot 曲线。
2. **Iter 2（对比能力）**：Ghost Trailer（OT-MPC vs iLQR 挂车扫掠）+ CV vs 车端预测对比线 + 8 圆包络开关 + 走廊带。
3. **Iter 3（工程提效）**：固化一份 Foxglove Layout `.json` 存入仓库；增加 `--only-hard-windows` 自动裁剪 `mrm==1` 或 `trl_gap_m < 0.5` 前后 5 秒导出精选 `.mcap`。
