#!/usr/bin/env python3
"""Publish a deterministic, geometrically rich scene; only the renderer uses it."""
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2
from std_msgs.msg import Header


def scene_points():
    points = []
    def plane(axis, value, a, b):
        u, v = np.meshgrid(a, b)
        xyz = np.zeros((u.size, 3), dtype=np.float32)
        xyz[:, axis] = value
        remaining = [i for i in range(3) if i != axis]
        xyz[:, remaining[0]], xyz[:, remaining[1]] = u.ravel(), v.ravel()
        points.append(xyz)
    step = 0.10
    x, y, z = np.arange(-3, 12.01, step), np.arange(-6, 6.01, step), np.arange(0, 5.01, step)
    plane(2, 0, x, y)
    plane(2, 5, x, y)
    for wall in (-6, 6): plane(1, wall, x, z)
    for wall in (-3, 12): plane(0, wall, y, z)
    # Asymmetric columns constrain translation and yaw; the central column
    # obstructs the straight path to (7, 0), requiring an avoidance manoeuvre.
    for cx, cy, radius, height in [(3, 0, .6, 3.5), (1, 3, .45, 3), (5, -3, .6, 4), (8, 2.5, .5, 3.5), (-1, -3, .5, 3)]:
        theta, zz = np.meshgrid(np.arange(0, 2*np.pi, step/radius), np.arange(0, height, step))
        points.append(np.column_stack((cx + radius*np.cos(theta.ravel()), cy + radius*np.sin(theta.ravel()), zz.ravel())))
    return np.vstack(points)


if __name__ == '__main__':
    rospy.init_node('normal_scene')
    pub = rospy.Publisher('/sim/global_cloud', PointCloud2, queue_size=1, latch=True)
    xyz = scene_points()
    # MARSIM's PointXYZI input expects intensity as well as xyz.
    from sensor_msgs.msg import PointField
    fields = [PointField(name=n, offset=4*i, datatype=PointField.FLOAT32, count=1) for i,n in enumerate(('x','y','z','intensity'))]
    cloud = point_cloud2.create_cloud(Header(frame_id='world'), fields, np.column_stack((xyz, np.ones(len(xyz)))))
    rate = rospy.Rate(.5)
    while not rospy.is_shutdown():
        cloud.header.stamp = rospy.Time.now()
        pub.publish(cloud)
        rate.sleep()
