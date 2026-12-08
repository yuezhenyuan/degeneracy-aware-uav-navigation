#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Current-scan conditional translation geometry. No map, truth, corridor axis,
// trajectory or scene metadata. Normals with line-like support are excluded.
class ScanGeometryGate {
public:
    double enter_ratio=0.003, exit_ratio=0.01;
    int recovery_frames=5;
    double recovery_step=0.2;
    bool valid=false;
    int supported=0;
    double elapsed_ms=0.;
    Eigen::Vector3d values=Eigen::Vector3d::Zero();
    Eigen::Matrix3d basis=Eigen::Matrix3d::Identity(); // LiDAR frame, ascending eigenvalues
    Eigen::Vector3d gains=Eigen::Vector3d::Ones();
    std::array<bool,3> weak{{false,false,false}};
    std::array<int,3> healthy{{0,0,0}};

    template<class Point>
    void observe(const typename pcl::PointCloud<Point>::ConstPtr &cloud) {
        valid=false; supported=0;
        Eigen::Matrix3d information=Eigen::Matrix3d::Zero();
        if (cloud && cloud->size()>=30) {
            pcl::KdTreeFLANN<Point> tree; tree.setInputCloud(cloud);
            std::vector<int> indices(30);std::vector<float> distances(30);
            const size_t count=std::min<size_t>(4000,cloud->size());
            for (size_t sample=0;sample<count;++sample) {
                size_t index=sample*(cloud->size()-1)/std::max<size_t>(count-1,1);
                if (tree.nearestKSearch(cloud->points[index],30,indices,distances)!=30 || distances.back()>=0.64f) continue;
                Eigen::Vector3d mean=Eigen::Vector3d::Zero();
                for (int j:indices) mean+=cloud->points[j].getVector3fMap().template cast<double>();
                mean/=30.;
                Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
                for (int j:indices) {
                    Eigen::Vector3d d=cloud->points[j].getVector3fMap().template cast<double>()-mean;
                    covariance.noalias()+=d*d.transpose()/30.;
                }
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> fit(covariance);
                if (fit.info()!=Eigen::Success) continue;
                const auto &e=fit.eigenvalues();
                if (e(1)<=.05*std::max(e(2),1e-12) || e(0)>=.05*std::max(e(1),1e-12) || e(0)>=.0009) continue;
                Eigen::Vector3d n=fit.eigenvectors().col(0);
                information.noalias()+=n*n.transpose();++supported;
            }
        }
        if (supported>=100) {
            information/=supported;
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solve(information);
            if (solve.info()==Eigen::Success && solve.eigenvalues().allFinite()) {
                values=solve.eigenvalues().cwiseMax(0.);basis=solve.eigenvectors();valid=true;
            }
        }
        if (!valid) {
            values.setZero();gains.setZero();weak={{true,true,true}};healthy={{0,0,0}};
            return;
        }
        for (int i=0;i<3;++i) {
            double ratio=values(i)/std::max(values(2),1e-12);
            if (ratio<=enter_ratio) {weak[i]=true;healthy[i]=0;gains(i)=0.;}
            else if (weak[i]) {
                healthy[i]=(ratio>=exit_ratio) ? healthy[i]+1 : 0;
                if (healthy[i]>=recovery_frames) weak[i]=false;
            }
            if (!weak[i]) gains(i)=std::min(1.,gains(i)+recovery_step);
        }
    }

    Eigen::Matrix3d projection(const Eigen::Matrix3d &lidar_to_world) const {
        if (!valid) return Eigen::Matrix3d::Zero();
        Eigen::Matrix3d world_basis=lidar_to_world*basis;
        return world_basis*gains.asDiagonal()*world_basis.transpose();
    }
};

// Matching plane reliability: used only by automatic mode.
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <cmath>
// A line admits infinitely many planes; fitting n*p=-1 alone can invent axial
// normals. Require genuine 2D support, then fit a centroid-based PCA plane.
template<class Points>
bool supported_plane(const Points &points,Eigen::Vector4f &plane) {
    if(points.size()<5)return false;
    Eigen::Vector3d mean=Eigen::Vector3d::Zero();
    for(const auto &p:points) {
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))return false;
        mean+=Eigen::Vector3d(p.x,p.y,p.z);
    }
    mean/=points.size();Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
    for(const auto &p:points) {Eigen::Vector3d d=Eigen::Vector3d(p.x,p.y,p.z)-mean;covariance.noalias()+=d*d.transpose()/points.size();}
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> fit(covariance);
    if(fit.info()!=Eigen::Success)return false;
    const auto &e=fit.eigenvalues();
    if(e(1)<=.05*std::max(e(2),1e-12)||e(0)>=.05*std::max(e(1),1e-12)||e(0)>=.0009)return false;
    Eigen::Vector3d n=fit.eigenvectors().col(0);double offset=-n.dot(mean);
    for(const auto &p:points)if(std::abs(n.dot(Eigen::Vector3d(p.x,p.y,p.z))+offset)>.1)return false;
    plane.head<3>()=n.cast<float>();plane(3)=float(offset);return true;
}
