#include "plan_env/grid_map.h"
#include <sstream>

bool GridMap::resetRecovery(std_srvs::Trigger::Request&,std_srvs::Trigger::Response& out) {
  // Only EGO storage is touched. FAST-LIO has an independent map/process.
  const size_t old_occupied=std::count(md_.occupancy_buffer_inflate_.begin(),md_.occupancy_buffer_inflate_.end(),1);
  resetBuffer();
  std::fill(md_.occupancy_buffer_.begin(),md_.occupancy_buffer_.end(),mp_.clamp_min_log_-mp_.unknown_flag_);
  std::fill(md_.count_hit_.begin(),md_.count_hit_.end(),0);
  std::fill(md_.count_hit_and_miss_.begin(),md_.count_hit_and_miss_.end(),0);
  std::fill(md_.flag_traverse_.begin(),md_.flag_traverse_.end(),-1);
  std::fill(md_.flag_rayend_.begin(),md_.flag_rayend_.end(),-1);
  while(!md_.cache_voxel_.empty())md_.cache_voxel_.pop();
  recovery_observed_.assign(md_.occupancy_buffer_inflate_.size(),0);
  recovery_unknown_guard_=true;recovery_frames_=recovery_free_voxels_=recovery_rays_=0;
  recovery_reset_stamp_=ros::Time::now();recovery_last_cloud_=ros::Time();
  out.success=true;std::ostringstream info;
  info<<"{\"cleared_occupied_voxels\":"<<old_occupied<<",\"remaining_occupied_voxels\":0,\"unknown_blocked\":true,\"localization_map_touched\":false}";
  out.message=info.str();return true;
}

void GridMap::observeRecovery(const pcl::PointCloud<pcl::PointXYZ>& cloud,const ros::Time& stamp) {
  if(!recovery_unknown_guard_ || stamp<=recovery_reset_stamp_)return;
  // Only actual post-reset laser rays clear unknown. No occupancy reset implies free.
  for(const auto& pt:cloud.points){
    Eigen::Vector3d hit(pt.x,pt.y,pt.z);
    if(!hit.allFinite())continue;
    Eigen::Vector3d delta=hit-md_.camera_pos_;double length=delta.norm();
    if(length<0.2)continue;
    double travel=std::min(length-0.1,mp_.local_update_range_.maxCoeff());
    RayCaster ray;Eigen::Vector3d cell;
    ray.setInput((md_.camera_pos_-mp_.map_origin_)*mp_.resolution_inv_,
      (md_.camera_pos_+delta*(travel/length)-mp_.map_origin_)*mp_.resolution_inv_);
    while(ray.step(cell)){
      Eigen::Vector3i id=cell.cast<int>();if(!isInMap(id))continue;
      int address=toAddress(id);
      if(!recovery_observed_[address]){recovery_observed_[address]=1;++recovery_free_voxels_;}
    }
    ++recovery_rays_;
  }
  ++recovery_frames_;recovery_last_cloud_=stamp;
}

bool GridMap::recoveryReadiness(std_srvs::Trigger::Request&,std_srvs::Trigger::Response& out) {
  double age=recovery_last_cloud_.isZero()?1e9:(ros::Time::now()-recovery_last_cloud_).toSec();
  out.success=recovery_unknown_guard_ && recovery_frames_>=10 && recovery_free_voxels_>=5000 && age<0.3;
  std::ostringstream s;s<<"{\"frames\":"<<recovery_frames_<<",\"observed_voxels\":"<<recovery_free_voxels_<<",\"rays\":"<<recovery_rays_<<",\"cloud_age_s\":"<<age<<",\"unknown_blocked\":"<<(recovery_unknown_guard_?"true":"false")<<"}";
  out.message=s.str();return true;
}
