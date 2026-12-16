"""Offline ROS1 benchmark. Pass directory containing Livox 0.npz and RS 1.npz."""
import io
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField
from tf.transformations import euler_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_dual_costmap as base


class Sink:
    def __init__(self, topic, cls, queue_size):
        self.resolved_name = topic

    def publish(self, msg):
        self.buf = io.BytesIO()
        rospy.msg.args_kwds_to_message(OccupancyGrid, (msg,), {}).serialize(self.buf)


def cloud(index, frame):
    raw = np.load(Path(sys.argv[1]) / ('%d.npz' % index))['raw'].astype('<f4')
    msg = PointCloud2(height=1, width=len(raw), point_step=12, row_step=12*len(raw),
                      fields=[PointField(a, i*4, PointField.FLOAT32, 1)
                              for i, a in enumerate('xyz')], data=raw.tobytes())
    msg.header.frame_id = frame
    return msg


def make_node():
    with patch.object(rospy, 'get_param', lambda key, default: default), \
            patch.object(rospy, 'Publisher', Sink), patch.object(rospy, 'loginfo'), \
            patch.object(base.tf2_ros, 'Buffer'), patch.object(base.tf2_ros, 'TransformListener'), \
            patch.object(base.message_filters, 'Subscriber'), \
            patch.object(base.message_filters, 'ApproximateTimeSynchronizer'):
        return base.DualCostmap()


def run(accelerated=True):
    node = make_node()
    if not accelerated:
        node.native = None
    poses = {'base_link': (np.eye(3), np.zeros(3)),
             'imu_link': (euler_matrix(-.006659,.022157,.008667)[:3,:3],
                          np.array([.558763,-.049376,.739897])),
             'livox_frame': (euler_matrix(-.008670,.017617,.014495)[:3,:3],
                             np.array([.761019,-.000813,.688913]))}
    node.lookup_pose = lambda name, stamp: poses[name]
    node.rslidar_pose = lambda header: (np.array([[.999717,.008665,-.022155],
                                                 [-.008814,.999939,-.006658],
                                                 [.022096,.006851,.999733]]),
                                       np.array([.638549,.048077,.88]))
    pair = cloud(0, 'livox_frame'), cloud(1, 'rslidar')
    times = []
    for i in range(33):
        stamp = rospy.Time.from_sec(1 + i*.1)
        for msg in pair:
            msg.header.stamp = stamp
        start = perf_counter()
        node.on_cloud_pair(*pair)
        times.append((perf_counter()-start)*1000)
    print('C++' if node.native else 'NumPy', 'ms p50/p95', np.percentile(times[3:], [50,95]))
    if hasattr(node, 'timings'):
        print('mean stages', np.mean(node.timings[3:], axis=0))
    output = []
    for pub, width in [(node.publisher,300), (node.global_publisher,250)]:
        grid = OccupancyGrid().deserialize(pub.buf.getvalue())
        assert grid.info.width == grid.info.height == width and grid.header.stamp == stamp
        assert len(grid.data) == width**2 and set(grid.data) == {-1,0,100}
        output.append(grid.data)
        print(pub.resolved_name, width, 'free/hit', grid.data.count(0), grid.data.count(100))
    return output


def compare_rays():
    native = base.load_trace()
    if not native:
        print("No native library, skipping DDA comparison")
        return
    rng = np.random.RandomState(19)
    for n in (20, 100, 500):
        for sensor in (np.array([n/2,n/2]), np.array([.1,.5]), rng.rand(2)*n):
            ends = np.vstack([rng.uniform(-n,2*n,(600,2)), sensor, [0,0], [n,n],
                              [sensor[0],0], [0,sensor[1]]])
            reference = np.where(rng.rand(n,n)<.01,100,-1).astype(np.int8)
            result = reference.copy()
            base.raytrace_free(reference, sensor, ends)
            native(result, n, *sensor, ends, len(ends), np.zeros((n,n),np.uint8))
            np.testing.assert_array_equal(result,reference)
    print("Native DDA matches NumPy")


if __name__ == '__main__':
    compare_rays()
    reference = run(accelerated=False)
    optimized = run()
    assert reference == optimized, "Grid mismatch"
    print("Both single-frame outputs match")
