"""Use existing worker/process isolation and raw checks; extend only trajectory validation."""
import argparse,math
import numpy as np
from .common import read
from .kinematics import pose

def run(path):
    import data_collection.worker as worker
    import data_collection.acceptance as acceptance
    from data_collection.processes import Processes
    from data_collection.common import write
    base_inspect=acceptance.inspect
    class Adapter(Processes):
        def launch(self,role,command):
            if role=='sensor':command=[('recovery_overnight.sensor'if x=='data_collection.sensor_node'else x)for x in command]
            return super().launch(role,command)
    def inspect(directory,spec,execution):
        import rosbag,json
        from scipy.spatial.transform import Rotation
        result=base_inspect(directory,spec,execution);starts=set();done=False;truth=[]
        with rosbag.Bag(str(directory/'sensors.bag'))as bag:
            for topic,msg,_ in bag.read_messages(topics=['/collection/status','/sim/ground_truth']):
                if topic=='/collection/status':
                    s=json.loads(msg.data)
                    if s.get('motion_start_stamp_ns')is not None:starts.add(s['motion_start_stamp_ns'])
                    done=done or s.get('done',False)
                else:truth.append(msg)
        good=len(starts)==1 and done and bool(truth);errors=np.zeros(4)
        if good:
            start=next(iter(starts));m=spec['run']['motion']
            for msg in truth:
                t=(msg.header.stamp.to_nsec()-start)*1e-9;p,v,a,r,w,f=pose(m,t)
                pp=msg.pose.pose.position;vv=msg.twist.twist.linear;q=msg.pose.pose.orientation;ww=msg.twist.twist.angular
                errors=np.maximum(errors,[np.linalg.norm(p-[pp.x,pp.y,pp.z]),np.linalg.norm(v-[vv.x,vv.y,vv.z]),(r.inv()*Rotation.from_quat([q.x,q.y,q.z,q.w])).magnitude(),np.linalg.norm(w-[ww.x,ww.y,ww.z])])
            good=bool(np.max(errors)<=1e-4 and (truth[-1].header.stamp.to_nsec()-start)*1e-9>=m['dwell_s']+m['duration_s']+m['post_dwell_s']-.25)
        good=good and not execution.get('interrupted')
        result['straight_only_motion_check']=result['motion_errors'];result['motion_errors']=dict(full_3d_position_m=float(errors[0]),velocity_mps=float(errors[1]),rotation_rad=float(errors[2]),body_gyro_radps=float(errors[3]));result['motion_execution_ok']=good
        result['status']=acceptance.classify(result['sensor_integrity_ok'],good,result['localization_complete'])
        result['training_eligible']=bool(result['sensor_integrity_ok']and good and result['localization_complete']and not result['invalid_segments'])
        write(directory/'acceptance.json',result);return result
    worker.Processes=Adapter;acceptance.inspect=inspect
    return worker.execute(path)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);a=p.parse_args();raise SystemExit(run(a.spec))
