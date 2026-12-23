#pragma once
#include <Eigen/Core>
// IKFoM: [p_world(0:3), theta_body(3:6), extrinsics, v, bg, ba, gravity].
// SO3 boxplus is R*Exp(delta): ROS fixed/world-axis attitude errors need R.
inline Eigen::Matrix<double,6,6> navigation_pose_covariance(
    const Eigen::Matrix<double,23,23>& P, const Eigen::Matrix3d& R) {
    Eigen::Matrix<double,6,23> J=Eigen::Matrix<double,6,23>::Zero();
    J.block<3,3>(0,0).setIdentity(); J.block<3,3>(3,3)=R;
    Eigen::Matrix<double,6,6> result=J*P*J.transpose();
    return .5*(result+result.transpose()).eval();
}
