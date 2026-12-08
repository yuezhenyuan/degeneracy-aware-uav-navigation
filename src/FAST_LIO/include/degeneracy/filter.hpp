#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
// Joseph covariance for a constrained gain Kc=S*K, where K is the unconstrained
// Kalman gain at this linearization. D=K*H*P equals K*(H*P*H'+R)*K'.
// This preserves prior variance in frozen directions; do not use P-Kc*H*P.
template<class Matrix>
Matrix projected_update_covariance(const Matrix &prior,const Matrix &optimal_KH,const Matrix &S) {
    Matrix d=(optimal_KH*prior).eval();
    d=((d+d.transpose())*.5).eval();
    Matrix result=(prior-S*d-d*S.transpose()+S*d*S.transpose()).eval();
    return ((result+result.transpose())*.5).eval();
}

// Reject only gyro-bias corrections that would rotate gravity into a weak
// translation direction. Gyro bias is in the IMU/body tangent frame. Rotation
// and the other bias directions remain observable/updateable; recovery follows P.
inline Eigen::Matrix3d gyro_bias_update_projection(const Eigen::Matrix3d &translation,
        const Eigen::Matrix3d &body_to_world,const Eigen::Vector3d &gravity) {
    if (!gravity.allFinite() || gravity.norm()<1e-6) return Eigen::Matrix3d::Zero();
    const Eigen::Vector3d g=body_to_world.transpose()*gravity.normalized();
    Eigen::Matrix3d cross;
    cross << 0.,-g.z(),g.y(),g.z(),0.,-g.x(),-g.y(),g.x(),0.;
    const Eigen::Matrix3d weak=Eigen::Matrix3d::Identity()-translation;
    const Eigen::Matrix3d rejected=cross.transpose()*body_to_world.transpose()*weak*body_to_world*cross;
    return Eigen::Matrix3d::Identity()-(rejected+rejected.transpose())*.5;
}

// Coordinate attitude, accelerometer-bias and gravity updates so their combined
// weak-direction acceleration change follows the translation gains. C is the
// Jacobian of R(f-ba)+g. The minimum-norm calibration correction uses a fixed
// metric: using the evolving covariance here can create an ill-conditioned
// oblique projector in long degenerate segments.
template<class Matrix>
Matrix inertial_update_projection(const Matrix &prior,const Eigen::Matrix3d &translation,
        const Eigen::Matrix3d &body_to_world,const Eigen::Vector3d &gravity,
        const Eigen::Matrix<double,3,2> &gravity_tangent,const Eigen::Vector3d &specific_force,int mode) {
    Matrix result=Matrix::Identity();
    result.template block<3,3>(0,0)=translation;
    result.template block<3,3>(12,12)=translation;
    if(mode==0 || mode==6)return result;
    // Diagnostic only: pause all body-frame gyro-bias measurement corrections
    // whenever any geometric gain is below one; propagation is unchanged.
    if(mode==4) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> e(translation);
        if(e.eigenvalues().minCoeff()<1.-1e-10) result.template block<3,3>(15,15).setZero();
        return result;
    }
    if(mode==1 || mode==2)result.template block<3,3>(15,15)=gyro_bias_update_projection(translation,body_to_world,gravity);
    if(mode==1)return result;
    Eigen::Matrix3d cross;
    cross << 0.,-specific_force.z(),specific_force.y(),specific_force.z(),0.,-specific_force.x(),-specific_force.y(),specific_force.x(),0.;
    Eigen::Matrix<double,3,Matrix::RowsAtCompileTime> c=Eigen::Matrix<double,3,Matrix::RowsAtCompileTime>::Zero();
    c.template block<3,3>(0,3)=-body_to_world*cross;
    c.template block<3,3>(0,18)=-body_to_world;
    c.template block<3,2>(0,21)=gravity_tangent;
    Matrix mask=Matrix::Zero();
    // Mode 5 preserves every attitude and gyro-bias gain row. Only the
    // unobservable calibration combination (ba, S2 gravity) absorbs the
    // weak-acceleration consistency constraint. No fixed attitude or bias.
    if(mode!=5)mask.template block<3,3>(3,3).setIdentity();
    mask.template block<5,5>(18,18).setIdentity();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> directions(translation);
    Eigen::Vector3d active=directions.eigenvalues().unaryExpr([](double x){return x<1.-1e-10 ? 1. : 0.;});
    if(active.maxCoeff()==0.)return result;
    Eigen::Matrix3d support=directions.eigenvectors()*active.asDiagonal()*directions.eigenvectors().transpose();
    Eigen::Matrix<double,3,Matrix::RowsAtCompileTime> constrained=support*c;
    Eigen::Matrix3d m=constrained*mask*constrained.transpose();m=((m+m.transpose())*.5).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(m);
    Eigen::Vector3d inverse=eig.eigenvalues().unaryExpr([&](double x){return x>1e-12*std::max(1.,eig.eigenvalues().maxCoeff()) ? 1./x : 0.;});
    Eigen::Matrix3d mi=eig.eigenvectors()*inverse.asDiagonal()*eig.eigenvectors().transpose();
    result.noalias()-=mask*constrained.transpose()*mi*(Eigen::Matrix3d::Identity()-translation)*c;
    return result;
}

// Explicit Joseph products avoid subtracting nearly equal covariance terms.
// This also remains valid when numerical linear solves make K slightly nonoptimal.
template<class Matrix,class Gain>
Matrix stable_projected_covariance(const Matrix &prior,const Matrix &kh,const Matrix &s,
        const Gain &gain,double measurement_variance) {
    const Matrix a=(Matrix::Identity()-s*kh).eval();
    const auto constrained_gain=(s*gain).eval();
    Matrix result=(a*prior*a.transpose()+measurement_variance*constrained_gain*constrained_gain.transpose()).eval();
    return ((result+result.transpose())*.5).eval();
}
