"""Single-frame occupancy regression tests, with no ROS master or publishers."""
import unittest
from time import perf_counter

import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid
from benchmark_dual_costmap import base, make_node


class FrameTest(unittest.TestCase):
    def setUp(self):
        self.node = make_node()
        self.t = 0

    def frame(self, points=(), rays=()):
        self.t += 1
        self.node.started = perf_counter()
        self.node.publish_grid(rospy.Time.from_sec(self.t * .1), (np.eye(3), np.zeros(3)),
                               np.asarray(points).reshape(-1, 2), rays)
        result = []
        for pub, width, res, origin in [(self.node.publisher, 300, .1, -15),
                                        (self.node.global_publisher, 250, .2, -25)]:
            msg = OccupancyGrid().deserialize(pub.buf.getvalue())
            self.assertEqual((msg.info.width, msg.info.height), (width, width))
            self.assertAlmostEqual(msg.info.resolution, res)
            self.assertEqual(msg.info.origin.position.x, origin)
            self.assertEqual(msg.info.origin.position.y, origin)
            result.append(np.array(msg.data).reshape(width, width))
        return result

    def test_disappearing_obstacle_and_free_space(self):
        rays = [(np.zeros(2), np.array([[5., .05], [5., .26], [5., .4]]))]
        for native in [self.node.native, None]:
            self.node.native = native
            fine, coarse = self.frame([(3.05, .05)] * 10, rays)
            self.assertEqual((fine[150,180], coarse[125,140]), (100,100))
            fine, coarse = self.frame(rays=rays)
            self.assertEqual((fine[150,180], coarse[125,140]), (0,0))
            fine, coarse = self.frame()
            self.assertEqual((fine[150,180], coarse[125,140]), (-1,-1))
            self.assertEqual(fine[150,150], 0)

    def test_threshold_and_no_history(self):
        self.frame([(3.05, .05)] * 10)
        fine, coarse = self.frame([(3.05, .05)] * 9)
        self.assertEqual((fine[150,180], coarse[125,140]), (-1,-1))

    def test_global_only(self):
        fine, coarse = self.frame([(20.05, .05)] * 10)
        self.assertFalse((fine == 100).any())
        self.assertEqual(coarse[125,225], 100)

    def test_pool(self):
        cells = np.array([[-1,-1,0,0,0,0],[100,0,0,0,0,-1]], dtype=np.int8)
        np.testing.assert_array_equal(base.downsample_global(cells), [[100,0,-1]])


if __name__ == '__main__':
    unittest.main()
