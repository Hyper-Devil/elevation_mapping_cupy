#!/usr/bin/env python3
"""Fuse Livox and RoboSense point clouds into a rolling ROS1 OccupancyGrid.

Run with python3. The default inputs are /livox/points and /rslidar_points.
The default output is /dual_costmap in odom, centered on base_link.
Each grid starts unknown. Clear the vehicle footprint and measured free rays.
The base_link XY plane is the reference for height filtering and the RoboSense height.
Sensor-frame exclusion boxes apply before projection, followed by the imu_link filter.
"""

import message_filters
import numpy as np
import rospy
import tf2_ros
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField

from generate_livox_costmap import _quat_to_rot


UNKNOWN, FREE, OCCUPIED = -1, 0, 100
IMU_BOX_MIN = np.array([-1.30, -0.40, -0.77])
IMU_BOX_MAX = np.array([0.40, 0.40, 0.25])
# Match the unpadded base_link rectangle in nav2_params_offline_livox_50hz.yaml.
FOOTPRINT_HALF_LENGTH = 0.775
FOOTPRINT_HALF_WIDTH = 0.40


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
        output_topic = rospy.get_param("~output_topic", "dual_costmap")
        self.costmap_frame = rospy.get_param("~costmap_frame", "odom")
        self.robot_frame = rospy.get_param("~robot_frame", "base_link")
        self.rslidar_frame = rospy.get_param("~rslidar_frame", "rslidar")
        self.fast_lio_body_frame = rospy.get_param("~fast_lio_body_frame", "body")
        self.fast_lio_mapping_ns = rospy.get_param("~fast_lio_mapping_ns", "/mapping")
        self.rslidar_extrinsic = None

        self.resolution = rospy.get_param("~resolution", 0.10)
        self.local_size = rospy.get_param("~local_size", 20.0)
        self.rslidar_height = rospy.get_param("~rslidar_height", 0.88)
        self.min_obstacle_height = rospy.get_param("~min_obstacle_height", 0.2)
        self.max_obstacle_height = rospy.get_param("~max_obstacle_height", 2.0)
        self.min_clear_height = rospy.get_param("~min_clear_height", -0.20)
        self.sensor_max_range = rospy.get_param("~sensor_max_range", 15.0)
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
        if self.n_cells < 1 or self.min_points_per_cell < 1:
            raise ValueError("The map and obstacle point threshold must be at least one cell/point")
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_timeout = rospy.Duration(0.15)
        self.publisher = rospy.Publisher(output_topic, OccupancyGrid, queue_size=1)
        self.cloud_subscribers = [
            message_filters.Subscriber(topic, PointCloud2, queue_size=1, buff_size=8 * 1024 * 1024)
            for topic in (livox_topic, rslidar_topic)
        ]
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            self.cloud_subscribers, queue_size=5, slop=sync_slop
        )
        self.synchronizer.registerCallback(self.on_cloud_pair)
        rospy.loginfo("Dual costmap: %s + %s -> %s (%s, pair slop %.3f s)",
                      livox_topic, rslidar_topic, self.publisher.resolved_name,
                      self.costmap_frame, sync_slop)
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

    def publish_grid(self, stamp, robot_pose, obstacles, rays):
        _, robot_position = robot_pose
        origin = robot_position[:2] - self.n_cells * self.resolution / 2.0
        grid = np.full((self.n_cells, self.n_cells), UNKNOWN, dtype=np.int8)
        indices = np.floor((obstacles - origin) / self.resolution).astype(np.intp)
        cols, rows = indices.T
        valid = ((cols >= 0) & (cols < self.n_cells) & (rows >= 0) & (rows < self.n_cells))
        linear_indices = rows[valid] * self.n_cells + cols[valid]
        counts = np.bincount(linear_indices, minlength=grid.size).reshape(grid.shape)
        grid[counts >= self.min_points_per_cell] = OCCUPIED
        # Self returns must not stop rays from reaching the surrounding map.
        clear_footprint(grid, origin, self.resolution, robot_pose)
        for sensor, endpoints in rays:
            offsets = endpoints - sensor
            distance = np.linalg.norm(offsets, axis=1)
            scale = self.sensor_max_range / np.maximum(distance, self.sensor_max_range)
            sensor_cell = (sensor - origin) / self.resolution
            endpoint_cells = sensor_cell + offsets * scale[:, None] / self.resolution
            raytrace_free(grid, sensor_cell, endpoint_cells)

        message = OccupancyGrid()
        message.header.stamp = stamp
        message.header.frame_id = self.costmap_frame
        message.info.resolution = self.resolution
        message.info.width = message.info.height = self.n_cells
        message.info.origin.position.x, message.info.origin.position.y = origin
        message.info.origin.orientation.w = 1.0
        message.data = grid.ravel().tolist()
        self.publisher.publish(message)


if __name__ == "__main__":
    rospy.init_node("generate_dual_costmap", anonymous=True)
    node = DualCostmap()
    rospy.spin()
