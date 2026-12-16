#!/usr/bin/env python3
"""Fuse Livox and RoboSense point clouds into a rolling ROS1 OccupancyGrid.

Run with python3. The default inputs are /livox/points and /rslidar_points.
Publish /dual_costmap_local and /dual_costmap_global in odom, centered on base_link.
Each grid starts unknown. Clear the vehicle footprint and measured free rays.
The base_link XY plane is the reference for height filtering and the RoboSense height.
Sensor-frame exclusion boxes apply before projection, followed by the imu_link filter.
"""

import ctypes as ct
from pathlib import Path
from time import perf_counter

import message_filters
import numpy as np
import rospy
import tf2_ros
from rospy.numpy_msg import numpy_msg
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField

from generate_livox_costmap import _quat_to_rot


UNKNOWN, FREE, OCCUPIED = -1, 0, 100
IMU_BOX_MIN = np.array([-1.30, -0.40, -0.77])
IMU_BOX_MAX = np.array([0.40, 0.40, 0.25])
# Match the unpadded base_link rectangle in nav2_params_offline_livox_50hz.yaml.
FOOTPRINT_HALF_LENGTH = 0.775
FOOTPRINT_HALF_WIDTH = 0.40


GridMessage = numpy_msg(OccupancyGrid)


def load_trace():
    lib = Path(__file__).resolve().with_name('_costmap_trace.so')
    try:
        trace = ct.CDLL(str(lib)).trace_v1
    except (OSError, AttributeError):
        return None
    trace.restype = None
    trace.argtypes = [np.ctypeslib.ndpointer(np.int8, 2, flags='C_CONTIGUOUS,WRITEABLE'),
                      ct.c_int, ct.c_double, ct.c_double,
                      np.ctypeslib.ndpointer(np.float64, 2, flags='C_CONTIGUOUS'),
                      ct.c_size_t, np.ctypeslib.ndpointer(np.uint8, 2, flags='C_CONTIGUOUS,WRITEABLE')]
    return trace


def downsample_global(grid):
    """Preserve any hit; a free coarse cell needs four known free children."""
    a, b = grid[::2, ::2], grid[::2, 1::2]
    c, d = grid[1::2, ::2], grid[1::2, 1::2]
    result = np.maximum(np.maximum(a, b), np.maximum(c, d))
    mixed = (result == FREE) & ((a | b | c | d) != FREE)
    result[mixed] = UNKNOWN
    return result


def clear_footprint(grid, origin, resolution, robot_pose):
    """Clear cells whose centers lie in the yaw-rotated Nav2 footprint."""
    rotation, position = robot_pose
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    radius = np.hypot(FOOTPRINT_HALF_LENGTH, FOOTPRINT_HALF_WIDTH)
    center = position[:2] - origin
    x0, y0 = np.maximum(0, np.floor((center - radius) / resolution).astype(int))
    x1, y1 = np.minimum(grid.shape[::-1], np.ceil((center + radius) / resolution).astype(int))
    x = (np.arange(x0, x1) + 0.5) * resolution - center[0]
    y = (np.arange(y0, y1)[:, None] + 0.5) * resolution - center[1]
    inside = ((np.abs(c*x + s*y) <= FOOTPRINT_HALF_LENGTH) &
              (np.abs(-s*x + c*y) <= FOOTPRINT_HALF_WIDTH))
    grid[y0:y1, x0:x1][inside] = FREE


def cloud_xyz(message):
    fields = {field.name: field for field in message.fields}
    formats = {PointField.FLOAT32: "f4", PointField.FLOAT64: "f8"}
    coordinates = [fields.get(axis) for axis in ("x", "y", "z")]
    if any(field is None or field.datatype not in formats or field.count != 1
           for field in coordinates):
        raise ValueError("PointCloud2 needs scalar float x, y, z fields")

    byte_order = ">" if message.is_bigendian else "<"
    dtype = np.dtype({
        "names": ["x", "y", "z"],
        "formats": [byte_order + formats[field.datatype] for field in coordinates],
        "offsets": [field.offset for field in coordinates],
        "itemsize": message.point_step,
    })
    records = np.ndarray(
        (message.height, message.width), dtype=dtype, buffer=message.data,
        strides=(message.row_step, message.point_step),
    )
    points = np.column_stack([records[axis].ravel() for axis in ("x", "y", "z")])
    return points[np.isfinite(points).all(axis=1)]


def raytrace_free(grid, sensor, endpoints):
    """Clear measured rays in continuous grid coordinates up to the first obstacle."""
    limits = np.array(grid.shape[::-1])
    directions = endpoints - sensor
    parallel = directions == 0
    outside = (sensor < 0) | (sensor >= limits)
    inverse = np.divide(1.0, directions, out=np.zeros_like(directions), where=~parallel)
    first = -sensor * inverse
    last = (limits - sensor) * inverse
    enter = np.maximum(0, np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=1))
    leave = np.minimum(1, np.where(parallel, np.inf, np.maximum(first, last)).min(axis=1))
    intersects = (enter < leave) & ~(parallel & outside).any(axis=1)
    directions = directions[intersects]
    upper = np.nextafter(limits.astype(float), -np.inf)
    starts = np.clip(sensor + directions * enter[intersects, None], 0, upper)
    ends = np.clip(sensor + directions * leave[intersects, None], 0, upper)
    end_cells = np.floor(ends).astype(np.intp)

    # One measured ray per endpoint cell and sensor is enough for clearing.
    _, unique = np.unique(end_cells[:, 1] * limits[0] + end_cells[:, 0], return_index=True)
    starts = starts[unique]
    end_cells = end_cells[unique]
    directions = ends[unique] - starts
    cells = np.floor(starts).astype(np.intp)
    steps = np.sign(directions).astype(np.intp)
    boundaries = cells + (steps > 0)
    crossing = np.divide(boundaries - starts, directions,
                         out=np.full_like(directions, np.inf), where=directions != 0)
    interval = np.divide(1.0, np.abs(directions),
                         out=np.full_like(directions, np.inf), where=directions != 0)
    active = np.arange(len(cells))
    while len(active):
        current = cells[active]
        unfinished = (current != end_cells[active]).any(axis=1)
        occupied = grid[current[:, 1], current[:, 0]] == OCCUPIED
        active = active[unfinished & ~occupied]
        current = cells[active]
        grid[current[:, 1], current[:, 0]] = FREE

        # At a corner, check both adjoining cells before taking the diagonal step.
        times = np.where(current != end_cells[active], crossing[active], np.inf)
        advance = times <= times.min(axis=1, keepdims=True) + 1e-10
        corners = active[advance.all(axis=1)]
        x, y = cells[corners].T
        sx, sy = steps[corners].T
        blocked = ((grid[y, x + sx] == OCCUPIED) | (grid[y + sy, x] == OCCUPIED))
        keep = ~np.isin(active, corners[blocked], assume_unique=True)
        active, advance = active[keep], advance[keep]
        cells[active] += np.where(advance, steps[active], 0)
        crossing[active] += np.where(advance, interval[active], 0)


class DualCostmap:
    def __init__(self):
        livox_topic = rospy.get_param("~livox_topic", "/livox/points")
        rslidar_topic = rospy.get_param("~rslidar_topic", "/rslidar_points")
        output_topic = rospy.get_param("~output_topic", "dual_costmap_local")
        global_topic = rospy.get_param("~global_output_topic", "dual_costmap_global")
        self.costmap_frame = rospy.get_param("~costmap_frame", "odom")
        self.robot_frame = rospy.get_param("~robot_frame", "base_link")
        self.rslidar_frame = rospy.get_param("~rslidar_frame", "rslidar")
        self.fast_lio_body_frame = rospy.get_param("~fast_lio_body_frame", "body")
        self.fast_lio_mapping_ns = rospy.get_param("~fast_lio_mapping_ns", "/mapping")
        self.rslidar_extrinsic = None

        self.resolution = rospy.get_param("~resolution", 0.10)
        self.local_size = rospy.get_param("~local_size", 30.0)
        self.rslidar_height = rospy.get_param("~rslidar_height", 0.88)
        self.min_obstacle_height = rospy.get_param("~min_obstacle_height", 0.2)
        self.max_obstacle_height = rospy.get_param("~max_obstacle_height", 2.0)
        self.min_clear_height = rospy.get_param("~min_clear_height", -0.20)
        self.sensor_max_range = rospy.get_param("~sensor_max_range", 25.0)
        self.min_points_per_cell = rospy.get_param("~min_points_per_cell", 10)
        self.min_range = rospy.get_param("~min_range", 0.25)
        sync_slop = rospy.get_param("~sync_slop", 0.075)
        if min(self.resolution, self.local_size, self.sensor_max_range, sync_slop) <= 0:
            raise ValueError("resolution, local_size, sensor_max_range and sync_slop must be positive")
        if not np.isfinite(self.rslidar_height) or self.rslidar_height <= 0:
            raise ValueError("rslidar_height must be finite and positive")
        if not self.min_clear_height <= self.min_obstacle_height <= self.max_obstacle_height:
            raise ValueError("Expected min_clear_height <= min_obstacle_height <= max_obstacle_height")
        self.n_cells = int(round(self.local_size / self.resolution))
        global_size = rospy.get_param("~global_size", 50.0)
        self.global_cells = int(round(global_size / self.resolution))
        if not 0 < self.n_cells <= self.global_cells or self.min_points_per_cell < 1:
            raise ValueError("Fine output must fit global grid and point threshold must be positive")
        for size, cells in ((self.local_size, self.n_cells), (global_size, self.global_cells)):
            if cells % 2 or not np.isclose(cells * self.resolution, size):
                raise ValueError("Map sizes must be even multiples of resolution")
        if not np.isfinite(self.sensor_max_range):
            raise ValueError("sensor_max_range must be finite")
        self.native = load_trace() if rospy.get_param("~native_trace", True) else None
        self.visited = np.empty((self.global_cells, self.global_cells), dtype=np.uint8)
        self.timings = []
        rospy.loginfo("Single-frame dual grid: %.1f m global, %.1f m local, %s rays",
                      global_size, self.local_size, "C++" if self.native else "NumPy")
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_timeout = rospy.Duration(0.15)
        self.publisher = rospy.Publisher(output_topic, OccupancyGrid, queue_size=1)
        self.global_publisher = rospy.Publisher(global_topic, OccupancyGrid, queue_size=1)
        self.cloud_subscribers = [
            message_filters.Subscriber(topic, PointCloud2, queue_size=1, buff_size=8 * 1024 * 1024)
            for topic in (livox_topic, rslidar_topic)
        ]
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            self.cloud_subscribers, queue_size=5, slop=sync_slop
        )
        self.synchronizer.registerCallback(self.on_cloud_pair)
        rospy.loginfo("Dual costmap: %s + %s -> %s and %s (%s, pair slop %.3f s)",
                      livox_topic, rslidar_topic, self.publisher.resolved_name,
                      self.global_publisher.resolved_name, self.costmap_frame, sync_slop)
        rospy.loginfo("Livox uses TF; RoboSense height above %s plane is %.2f m; "
                      "obstacles start at %.2f m", self.robot_frame, self.rslidar_height,
                      self.min_obstacle_height)

    def lookup_pose(self, source, stamp):
        transform = self.tf_buffer.lookup_transform(
            self.costmap_frame, source, stamp, self.tf_timeout
        ).transform
        t = transform.translation
        return _quat_to_rot(transform.rotation), np.array([t.x, t.y, t.z])

    def rslidar_pose(self, header):
        if (header.frame_id != self.rslidar_frame or self.tf_buffer.can_transform(
                self.costmap_frame, header.frame_id, rospy.Time(0))):
            return self.lookup_pose(header.frame_id, header.stamp)

        if self.rslidar_extrinsic is None:
            namespace = self.fast_lio_mapping_ns.rstrip("/")
            if rospy.get_param(namespace + "/extrinsic_est_en", True):
                raise ValueError("Missing RoboSense TF and no fixed FAST-LIO extrinsic")
            rotation = np.asarray(rospy.get_param(namespace + "/extrinsic_R")).reshape(3, 3)
            translation = np.asarray(rospy.get_param(namespace + "/extrinsic_T")).reshape(3)
            if not (np.isfinite(rotation).all() and np.isfinite(translation).all()):
                raise ValueError("FAST-LIO extrinsic contains non-finite values")
            if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                    or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
                raise ValueError("FAST-LIO extrinsic_R must be a rotation matrix")
            self.rslidar_extrinsic = rotation, translation
            rospy.loginfo("Using fixed FAST-LIO extrinsic %s -> %s because RoboSense TF is absent",
                          header.frame_id, self.fast_lio_body_frame)

        body_rotation, body_translation = self.lookup_pose(self.fast_lio_body_frame, header.stamp)
        rotation, translation = self.rslidar_extrinsic
        # FAST-LIO stores p_body = R_extrinsic @ p_rslidar + t_extrinsic.
        return body_rotation @ rotation, body_rotation @ translation + body_translation

    def project_returns(self, cloud, pose, robot_pose, imu_pose, *, exclude_x_min, exclude_x_max,
                        sensor_height=None):
        points = cloud_xyz(cloud)
        if self.min_range > 0:
            points = points[(np.abs(points[:, :2]) >= self.min_range).any(axis=1)]
        if len(points) == 0:
            raise ValueError("No usable points in " + cloud.header.frame_id)
        # Native sensor axes (+X forward, +Y left). Exclude all heights from
        # both marking and ray tracing. An empty result is valid for one sensor.
        x, y = points[:, 0], points[:, 1]
        excluded = (x >= exclude_x_min) & (x <= exclude_x_max) & (np.abs(y) <= 1.0)
        points = points[~excluded]
        rotation, translation = pose
        robot_rotation, robot_translation = robot_pose
        up = robot_rotation[:, 2]
        if sensor_height is not None:
            # Replace only the RoboSense vertical offset in base_link.
            height_correction = sensor_height - (translation - robot_translation) @ up
            translation = translation + height_correction * up
        points = (rotation @ points.T).T + translation
        imu_rotation, imu_translation = imu_pose
        points_in_imu = (imu_rotation.T @ (points - imu_translation).T).T
        inside_box = (
            (points_in_imu >= IMU_BOX_MIN) & (points_in_imu <= IMU_BOX_MAX)
        ).all(axis=1)
        points = points[~inside_box]
        height = np.einsum("ij,j->i", points - robot_translation, up)
        below_ceiling = height <= self.max_obstacle_height
        obstacles = points[(height >= self.min_obstacle_height) & below_ceiling, :2]
        endpoints = points[(height >= self.min_clear_height) & below_ceiling, :2]
        return obstacles, (translation[:2], endpoints)

    def on_cloud_pair(self, livox, rslidar):
        self.started = perf_counter()
        try:
            livox_stamp, rslidar_stamp = livox.header.stamp, rslidar.header.stamp
            if livox_stamp.is_zero() or rslidar_stamp.is_zero():
                raise ValueError("Both point clouds need nonzero timestamps")
            livox_pose = self.lookup_pose(livox.header.frame_id, livox_stamp)
            rslidar_pose = self.rslidar_pose(rslidar.header)
            livox_robot = self.lookup_pose(self.robot_frame, livox_stamp)
            rslidar_robot = livox_robot
            livox_imu = self.lookup_pose("imu_link", livox_stamp)
            rslidar_imu = livox_imu
            if rslidar_stamp != livox_stamp:
                rslidar_robot = self.lookup_pose(self.robot_frame, rslidar_stamp)
                rslidar_imu = self.lookup_pose("imu_link", rslidar_stamp)

            livox_obstacles, livox_ray = self.project_returns(
                livox, livox_pose, livox_robot, livox_imu, exclude_x_min=0.0, exclude_x_max=0.35
            )
            rslidar_obstacles, rslidar_ray = self.project_returns(
                rslidar, rslidar_pose, rslidar_robot, rslidar_imu,
                exclude_x_min=-2.0, exclude_x_max=1.0, sensor_height=self.rslidar_height
            )
            obstacles = np.concatenate((livox_obstacles, rslidar_obstacles))
            stamp, robot = (
                (rslidar_stamp, rslidar_robot) if rslidar_stamp > livox_stamp
                else (livox_stamp, livox_robot)
            )
            self.publish_grid(stamp, robot, obstacles, (livox_ray, rslidar_ray))
        except (tf2_ros.TransformException, KeyError, ValueError, TypeError) as error:
            rospy.logwarn_throttle(5.0, "Skipping dual costmap pair: %s", error)

    def trace(self, frame, origin, sensor, endpoints):
        sensor_cell = (sensor - origin) / self.resolution
        offsets = endpoints - sensor
        distance = np.hypot(offsets[:, 0], offsets[:, 1])
        scale = self.sensor_max_range / np.maximum(distance, self.sensor_max_range)
        cells = sensor_cell + offsets * (scale / self.resolution)[:, None]
        # Deduplicate before the full DDA clipping pass, keeping the first ray
        # per endpoint cell. Leave out-of-bounds endpoints to the clipper.
        n = self.global_cells
        if self.native and ((sensor_cell >= 0) & (sensor_cell < n)).all():
            self.visited.fill(0)
            self.native(frame, n, *sensor_cell, np.ascontiguousarray(cells, dtype=np.float64),
                        len(cells), self.visited)
            return
        ij = np.floor(cells).astype(np.intp)
        valid = (ij[:, 0] >= 0) & (ij[:, 0] < n) & (ij[:, 1] >= 0) & (ij[:, 1] < n)
        key = ij[:, 1] * n + ij[:, 0]
        key[~valid] = n*n + np.arange(np.count_nonzero(~valid))
        _, first = np.unique(key, return_index=True)
        raytrace_free(frame, sensor_cell, cells[np.sort(first)])

    def send(self, publisher, grid, origin, stamp, resolution):
        # rospy's NumPy serializer avoids boxing each int8 as a Python integer.
        msg = GridMessage()
        msg.header.stamp = stamp
        msg.header.frame_id = self.costmap_frame
        msg.info.resolution = resolution
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x, msg.info.origin.position.y = origin
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.ravel()
        publisher.publish(msg)

    def publish_grid(self, stamp, robot_pose, obstacles, rays):
        projected = perf_counter()
        # Anchor both grids to the same odom lattice. No observations survive a frame.
        center = robot_pose[1][:2]
        if not np.isfinite(center).all():
            raise ValueError("Invalid robot position")
        n = self.global_cells
        origin = (2 * np.rint(center / (2 * self.resolution)) - n // 2) * self.resolution
        cols, rows = np.floor((obstacles - origin) / self.resolution).astype(np.intp).T
        valid = (cols >= 0) & (cols < n) & (rows >= 0) & (rows < n)
        counts = np.bincount(rows[valid]*n + cols[valid], minlength=n*n)
        frame = np.full((n, n), UNKNOWN, dtype=np.int8)
        frame[counts.reshape(n, n) >= self.min_points_per_cell] = OCCUPIED
        clear_footprint(frame, origin, self.resolution, robot_pose)
        marked = perf_counter()
        for sensor, endpoints in rays:
            self.trace(frame, origin, sensor, endpoints)
        traced = perf_counter()
        start = (n - self.n_cells) // 2
        end = start + self.n_cells
        fine = frame[start:end, start:end]
        fine_origin = origin + start * self.resolution
        coarse = downsample_global(frame)
        pooled = perf_counter()
        self.send(self.publisher, fine, fine_origin, stamp, self.resolution)
        self.send(self.global_publisher, coarse, origin, stamp, 2*self.resolution)
        times = np.diff([self.started, projected, marked, traced, pooled, perf_counter()])*1000
        self.timings.append(times)
        if len(self.timings) >= 100:
            total = np.sum(self.timings, axis=1)
            rospy.loginfo("Dual grid ms/100 frames: mean stages TF+project/mark/trace/crop+pool/publish "
                          "%s, total p50/p95 %.1f/%.1f ms",
                          np.mean(self.timings, axis=0).round(2), *np.percentile(total, [50, 95]))
            self.timings.clear()


if __name__ == "__main__":
    rospy.init_node("generate_dual_costmap", anonymous=True)
    node = DualCostmap()
    rospy.spin()
