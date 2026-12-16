# Bunker 双雷达逐帧地图

在 ROS1 Noetic 的 `ros1_ugv` 容器中运行。先启动两路雷达、FAST-LIO 和 TF。进入本文件所在目录后执行以下命令。

```bash
source /opt/ros/noetic/setup.bash
source /home/ugv/catkin_ws/devel/setup.bash
bash build_costmap_trace.sh
python3 generate_dual_costmap.py
```

首次部署或修改 `costmap_trace.cpp` 后用支持 C++17 的 g++ 编译。缺少加速库时自动回退到 NumPy。可用 `_native_trace:=false` 强制走 NumPy。编译产物不随仓库分发。

脚本按时间戳配对 `/livox/points` 和 `/rslidar_points`，分别变换到 `odom`。默认同步容差 75 ms。每对点云共用一次栅格化和射线追踪，不跨帧保留障碍或空闲状态。

| 输出 | 范围 | 分辨率 | 用途 |
|---|---|---|---|
| `/dual_costmap_local` | 30 × 30 m | 0.10 m | 中心裁剪，Nav2 使用其中 10 × 10 m |
| `/dual_costmap_global` | 50 × 50 m | 0.20 m | 2 × 2 合并，任一占用则占用，全部空闲才空闲 |

默认在 0.10 m 细格内合计 10 个有效障碍点标障。清除足迹后，从两个雷达位置分别追踪至回波或首个障碍，最长 25 m。未观测区域保持未知。断流时下游可能保留最后一张地图，检查话题频率和时间戳。配套配置与实测记录见 [offline_nav2](https://github.com/Hyper-Devil/offline_nav2)。

## 离线验证

在同一目录运行 `python3 -B tests/test_dual_costmap.py`，检查连续帧无残留、点数阈值、远处障碍及粗图合并。另可用 `python3 -B tests/benchmark_dual_costmap.py 数据目录` 对照两种射线实现。数据目录需自备 Livox 的 `0.npz` 和速腾的 `1.npz`，各含传感器系 N × 3 坐标数组 `raw`。基准使用固定外参和模拟发布端，不含 TF 等待、桥接及实车跟踪耗时。
