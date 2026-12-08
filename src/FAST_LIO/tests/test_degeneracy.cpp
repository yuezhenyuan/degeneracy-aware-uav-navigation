// Run every algorithm invariant with one executable. Assertions stay enabled.
#include "degeneracy/geometry.hpp"
#include "degeneracy/filter.hpp"
#include "use-ikfom.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cassert>
#include <iostream>
#include <vector>


// ==========================================================================
// test_scan_degeneracy
// ==========================================================================

using Point=pcl::PointXYZ;
using Cloud=pcl::PointCloud<Point>;
Cloud::Ptr scene(double angle,bool cap=false) {
    Cloud::Ptr cloud(new Cloud);
    Eigen::Matrix3d r=Eigen::AngleAxisd(angle,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    auto add=[&](double x,double y,double z) {
        Eigen::Vector3d p=r*Eigen::Vector3d(x,y,z);
        cloud->push_back(Point(float(p.x()),float(p.y()),float(p.z())));
    };
    for(int ix=-45;ix<=45;++ix) {
        for(int iy=-15;iy<=15;++iy) {add(ix*.2,iy*.2,0);add(ix*.2,iy*.2,4);}
        for(int iz=0;iz<=20;++iz) {add(ix*.2,-3,iz*.2);add(ix*.2,3,iz*.2);}
    }
    if(cap) for(int iy=-15;iy<=15;++iy)for(int iz=0;iz<=20;++iz)add(3.4,iy*.2,iz*.2);
    return cloud;
}
void test_scan_degeneracy() {
    for(double angle:{0.,.645771823,1.570796327}) {
        ScanGeometryGate gate;gate.observe<Point>(scene(angle));
        assert(gate.valid && gate.supported>100);
        Eigen::Vector3d axis(std::cos(angle),std::sin(angle),0);
        assert(std::abs(gate.basis.col(0).dot(axis))>.999);
        auto projector=gate.projection(Eigen::Matrix3d::Identity());
        assert((projector*axis).norm()<1e-3);
        assert((projector*Eigen::Vector3d::UnitZ()).norm()>.99);
        Eigen::Vector3d side(-std::sin(angle),std::cos(angle),0);
        assert((projector*side).norm()>.99);
        // Observed geometry becoming informative must persist before restoration.
        for(int i=0;i<4;++i) {gate.observe<Point>(scene(angle,true));assert(gate.gains(0)==0.);}
        for(int i=0;i<6;++i)gate.observe<Point>(scene(angle,true));
        assert(gate.gains.minCoeff()>.999);
        // Returning to the smooth corridor must suppress it again immediately.
        gate.observe<Point>(scene(angle));assert(gate.gains(0)==0.);
        // Insufficient data must never silently certify healthy geometry.
        gate.observe<Point>(Cloud::Ptr(new Cloud));assert(!gate.valid && gate.gains.maxCoeff()==0.);
        std::cout<<"rotation "<<angle<<": direction, transverse constraints, recovery, re-entry, invalid data OK\n";
    }
}


// ==========================================================================
// test_directional_update
// ==========================================================================

void test_directional_update() {
    using M=Eigen::Matrix<double,8,8>;
    using HType=Eigen::Matrix<double,5,8>;
    for(int trial=0;trial<20;++trial) {
        M a=M::Random();M p=(a*a.transpose()+.1*M::Identity()).eval();
        HType h=HType::Random();Eigen::Matrix<double,5,5> noise=.03*Eigen::Matrix<double,5,5>::Identity();
        Eigen::Matrix<double,8,5> k=p*h.transpose()*(h*p*h.transpose()+noise).inverse();
        M kh=(k*h).eval();
        Eigen::Vector3d axis=Eigen::Vector3d::Random().normalized();
        for(double gain:{0.,.3,1.}) {
            M s=M::Identity();Eigen::Matrix3d d=Eigen::Matrix3d::Identity()-(1.-gain)*axis*axis.transpose();
            s.block<3,3>(0,0)=d;s.block<3,3>(3,3)=d;
            Eigen::Matrix<double,8,5> kc=s*k;
            M identity=M::Identity();M joseph=((identity-kc*h)*p*(identity-kc*h).transpose()+kc*noise*kc.transpose()).eval();
            M result=projected_update_covariance<M>(p,kh,s);
            assert((result-joseph).norm()<1e-10);
            assert((result-result.transpose()).norm()<1e-12);
            Eigen::SelfAdjointEigenSolver<M> eigen(result);assert(eigen.eigenvalues().minCoeff()>-1e-10);
            if(gain==0.) {
                Eigen::Matrix<double,8,1> weak=Eigen::Matrix<double,8,1>::Zero();weak.head<3>()=axis;
                assert(std::abs((weak.transpose()*result*weak)(0)-(weak.transpose()*p*weak)(0))<1e-10);
                assert((weak.transpose()*kc).norm()<1e-12);
            }
        }
    }
    std::cout<<"60 constrained-gain cases match direct Joseph covariance; PSD, frozen variance and blocked correction OK\n";
}


// ==========================================================================
// test_supported_plane
// ==========================================================================

struct P {double x,y,z;};
void test_supported_plane() {
    Eigen::Vector4f plane;
    std::vector<P> line={{0,3,0},{.1,3,0},{.2,3,0},{.3,3,0},{.4,3,0}};
    assert(!supported_plane(line,plane));
    line[2].z=.0001;assert(!supported_plane(line,plane));
    for(double angle:{0.,.645771823,1.570796327}) {
        Eigen::Matrix3d r=Eigen::AngleAxisd(angle,Eigen::Vector3d::UnitZ()).toRotationMatrix();
        std::vector<P> wall;
        for(auto p:std::vector<Eigen::Vector3d>{{0,3,0},{.2,3,0},{0,3,.2},{.2,3,.2},{.1,3,.1}}) {
            p=r*p;wall.push_back({p.x(),p.y(),p.z()});
        }
        assert(supported_plane(wall,plane));
        Eigen::Vector3d expected=r*Eigen::Vector3d::UnitY();
        assert(std::abs(plane.head<3>().cast<double>().dot(expected))>.999999);
        for(const auto &p:wall)assert(std::abs(plane.head<3>().cast<double>().dot(Eigen::Vector3d(p.x,p.y,p.z))+plane(3))<1e-6);
    }
    std::vector<P> corner={{0,0,0},{.2,0,0},{0,.2,0},{0,0,.2},{.2,.2,.2}};
    assert(!supported_plane(corner,plane));
    std::cout<<"Collinear and corner matches rejected; supported planes accurate at 0/37/90 degrees\n";
}


// ==========================================================================
// test_gravity_consistency
// ==========================================================================

void test_gravity_consistency() {
    state_ikfom state;
    state.grav=S2(vect3(Eigen::Vector3d(0.,0.,-9.81)));
    input_ikfom input;input.acc=vect3(Eigen::Vector3d(0.,0.,9.81));input.gyro=vect3(Eigen::Vector3d::Zero());
    const auto derivative=get_f(state,input);
    double residual=derivative.segment<3>(12).norm();
    std::cout<<"Stationary specific force + gravity residual: "<<residual<<" m/s^2\n";
    assert(residual<1e-12);
}

// Physical invariance: a weak translation axis must not receive a gyro-bias
// correction that tilts gravity into it, including a rotated IMU and corridor.
void test_inertial_coupling_guard() {
    for(double angle:{0.,.645771823,1.570796327}) {
        Eigen::Vector3d u(std::cos(angle),std::sin(angle),0.);
        Eigen::Matrix3d r=(Eigen::AngleAxisd(.43,Eigen::Vector3d::UnitZ())*
            Eigen::AngleAxisd(.17,Eigen::Vector3d::UnitX())).toRotationMatrix();
        Eigen::Vector3d gravity(0.,0.,-9.81);
        Eigen::Vector3d dangerous=r.transpose()*gravity.cross(u).normalized();
        Eigen::Vector3d vertical=r.transpose()*gravity.normalized();
        for(double gain:{0.,.3,1.}) {
            Eigen::Matrix3d p=Eigen::Matrix3d::Identity()-(1.-gain)*u*u.transpose();
            Eigen::Matrix3d b=gyro_bias_update_projection(p,r,gravity);
            assert((b*dangerous-gain*dangerous).norm()<1e-12);
            assert((b*vertical-vertical).norm()<1e-12);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(b);
            assert(eig.eigenvalues().minCoeff()>-1e-12 && eig.eigenvalues().maxCoeff()<1.+1e-12);
            Eigen::Matrix<double,23,23> s=Eigen::Matrix<double,23,23>::Identity();
            s.block<3,3>(0,0)=p;s.block<3,3>(12,12)=p;s.block<3,3>(15,15)=b;
            Eigen::Matrix<double,23,23> prior=Eigen::Matrix<double,23,23>::Identity();
            Eigen::Matrix<double,23,23> kh=.2*prior;
            auto posterior=projected_update_covariance(prior,kh,s);
            assert((posterior-posterior.transpose()).norm()<1e-12);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,23,23>> peig(posterior);
            assert(peig.eigenvalues().minCoeff()>0.);
            if(gain==0.) assert(std::abs(dangerous.dot(posterior.block<3,3>(15,15)*dangerous)-1.)<1e-12);
        }
    }
    std::cout<<"Directional gyro-bias guard: rotated body/axis, partial recovery, yaw preservation and covariance OK\n";
}

void test_acceleration_consistency_guard() {
    using M=Eigen::Matrix<double,23,23>;
    for(double angle:{0.,.645771823,1.570796327}) {
        state_ikfom st;st.rot=SO3((Eigen::AngleAxisd(.31,Eigen::Vector3d::UnitZ())*Eigen::AngleAxisd(.21,Eigen::Vector3d::UnitY())*Eigen::AngleAxisd(-.13,Eigen::Vector3d::UnitX())).toRotationMatrix());
        st.grav=S2(vect3(Eigen::Vector3d(0.,0.,-9.81)));
        input_ikfom in;in.acc=vect3(Eigen::Vector3d(.12,-.07,9.81));
        Eigen::Matrix<double,3,2> tangent;Eigen::Vector2d zero=Eigen::Vector2d::Zero();st.S2_Mx(tangent,zero,21);
        Eigen::Matrix<double,3,23> c=df_dx(st,in).block<3,23>(12,0);
        Eigen::Vector3d axis(std::cos(angle),std::sin(angle),0.);
        M random=M::Random();M prior=(random*random.transpose()+.1*M::Identity()).eval();
        for(double gain:{0.,.3,1.}) {
            Eigen::Matrix3d p=Eigen::Matrix3d::Identity()-(1.-gain)*axis*axis.transpose();
            M s=inertial_update_projection<M>(prior,p,st.rot.toRotationMatrix(),Eigen::Vector3d(0.,0.,-9.81),tangent,in.acc,2);
            assert((axis.transpose()*(c*s-p*c)).norm()<1e-9);
            M frozen=inertial_update_projection<M>(prior,p,st.rot.toRotationMatrix(),Eigen::Vector3d(0.,0.,-9.81),tangent,in.acc,4);
            assert((frozen.block<3,3>(15,15)-(gain<1.?Eigen::Matrix3d::Zero().eval():Eigen::Matrix3d::Identity().eval())).norm()<1e-12);
            assert((frozen.block<3,3>(3,3)-Eigen::Matrix3d::Identity()).norm()<1e-12);
            assert((frozen.block<5,5>(18,18)-Eigen::Matrix<double,5,5>::Identity()).norm()<1e-12);
            M reset_only=inertial_update_projection<M>(prior,p,st.rot.toRotationMatrix(),Eigen::Vector3d(0.,0.,-9.81),tangent,in.acc,6);
            M legacy=inertial_update_projection<M>(prior,p,st.rot.toRotationMatrix(),Eigen::Vector3d(0.,0.,-9.81),tangent,in.acc,0);
            assert((reset_only-legacy).norm()<1e-12);
            M calibration_only=inertial_update_projection<M>(prior,p,st.rot.toRotationMatrix(),Eigen::Vector3d(0.,0.,-9.81),tangent,in.acc,5);
            assert((axis.transpose()*(c*calibration_only-p*c)).norm()<1e-9);
            assert((calibration_only.block<3,3>(3,3)-Eigen::Matrix3d::Identity()).norm()<1e-12);
            assert((calibration_only.block<3,3>(15,15)-Eigen::Matrix3d::Identity()).norm()<1e-12);
            if(gain==1.)assert((calibration_only-M::Identity()).norm()<1e-12);
            M acceleration_only=inertial_update_projection<M>(prior,p,st.rot.toRotationMatrix(),Eigen::Vector3d(0.,0.,-9.81),tangent,in.acc,3);
            assert((axis.transpose()*(c*acceleration_only-p*c)).norm()<1e-9);
            assert((acceleration_only.block<3,3>(15,15)-Eigen::Matrix3d::Identity()).norm()<1e-12);
            assert((s.block<3,3>(0,0)-p).norm()<1e-12);
            assert((s.block<3,3>(12,12)-p).norm()<1e-12);
            if(gain==1.)assert((s-M::Identity()).norm()<1e-12);
            M kh=.2*M::Identity();M posterior=projected_update_covariance<M>(prior,kh,s);
            Eigen::SelfAdjointEigenSolver<M> eig(posterior);assert(eig.eigenvalues().minCoeff()>-1e-9);
            if(gain==0.)assert(std::abs((axis.transpose()*c*(posterior-prior)*c.transpose()*axis)(0))<1e-8);
        }
    }
    std::cout<<"Combined acceleration guard: weak C*S=gain*C, partial/full recovery and Joseph covariance OK\n";
}

void test_explicit_joseph() {
    using M=Eigen::Matrix<double,23,23>;
    using H=Eigen::Matrix<double,7,23>;
    for(int trial=0;trial<20;++trial) {
        M random=M::Random();M prior=(random*random.transpose()+1e-8*M::Identity()).eval();
        H h=H::Random();Eigen::Matrix<double,23,7> k=prior*h.transpose()*(h*prior*h.transpose()+.03*Eigen::Matrix<double,7,7>::Identity()).inverse();
        M kh=k*h;M s=M::Identity();s(0,0)=0.;s(15,15)=0.;s(3,18)=.2;s(18,3)=-.1;
        M stable=stable_projected_covariance<M>(prior,kh,s,k,.03);
        M shortcut=projected_update_covariance<M>(prior,kh,s);
        assert((stable-shortcut).norm()<1e-9);
        Eigen::SelfAdjointEigenSolver<M> eig(stable);assert(eig.eigenvalues().minCoeff()>-1e-9);
    }
    std::cout<<"Explicit constrained Joseph matches the equivalent formula for oblique gains; PSD OK\n";
}

void test_s2_reset_tangent() {
    S2 propagated(vect3(Eigen::Vector3d(0.,0.,-9.81)));
    S2 before=propagated;
    vect2 previous(Eigen::Vector2d(.17,-.11));before.boxplus(previous);
    vect2 correction(Eigen::Vector2d(.03,.02));
    S2 after=before;after.boxplus(correction);
    Eigen::Matrix<double,2,3> nx;after.S2_Nx_yy(nx);
    Eigen::Matrix<double,3,2> mx,old_mx;before.S2_Mx(mx,correction,true);propagated.S2_Mx(old_mx,correction,true);
    Eigen::Matrix2d numerical;
    for(int j=0;j<2;++j) {
        Eigen::Vector2d plus_delta=correction,minus_delta=correction;
        plus_delta(j)+=1e-6;minus_delta(j)-=1e-6;
        S2 plus=before,minus=before;plus.boxplus(vect2(plus_delta));minus.boxplus(vect2(minus_delta));
        vect2 ep,em;plus.boxminus(ep,after);minus.boxminus(em,after);
        numerical.col(j)=(ep-em)/2e-6;
    }
    std::cout<<"S2 reset finite difference errors: current tangent "<<(nx*mx-numerical).norm()<<", propagated tangent "<<(nx*old_mx-numerical).norm()<<"\n";
    assert((nx*mx-numerical).norm()<1e-6);
    assert((nx*old_mx-numerical).norm()>1e-3);
}

int main() {
    test_s2_reset_tangent();
    test_scan_degeneracy();
    test_directional_update();
    test_supported_plane();
    test_gravity_consistency();
    test_inertial_coupling_guard();
    test_acceleration_consistency_guard();
    test_explicit_joseph();
    return 0;
}
