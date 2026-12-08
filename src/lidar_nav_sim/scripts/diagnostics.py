#!/usr/bin/env python3
"""Independent scan audit, experiment recorder and offline IMU analysis.

Commands: audit | collect --output DIR | analyze DIR.
These diagnostics publish no filter, planner or control inputs.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path
import numpy as np
import rospy
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, Imu
from std_msgs.msg import Float64


# ==========================================================================
# 1. Independent point-cloud geometry audit
# ==========================================================================

def geometry(points):
    if len(points)<30: return None
    # Sample query locations, not the neighbourhood point set.
    sample=points[np.linspace(0,len(points)-1,min(6000,len(points)),dtype=int)]
    distance,index=cKDTree(points).query(sample,k=30)
    neighbours=points[index]
    delta=neighbours-neighbours.mean(axis=1)[:,None,:]
    cov=np.einsum('nki,nkj->nij',delta,delta)/30
    eigen,vectors=np.linalg.eigh(cov)
    supported=(distance[:,-1]<.8)&(eigen[:,1]>.05*np.maximum(eigen[:,2],1e-12))&(eigen[:,0]<.05*np.maximum(eigen[:,1],1e-12))&(eigen[:,0]<.03**2)
    normals=vectors[supported,:,0]
    if len(normals)<30: return None
    information=normals.T.dot(normals)/len(normals)
    values,directions=np.linalg.eigh(information); values=np.maximum(values,0)
    result=dict(matched_points=len(normals),query_points=len(sample),translation_ratio=values[0]/max(values[2],1e-12),mean_abs_plane_residual_m=float(np.sqrt(np.maximum(eigen[supported,0],0)).mean()))
    for i in range(3):
        result['eigenvalue_'+str(i)]=values[i]
        result['axis_information_'+str(i)]=information[i,i]
        result['weak_direction_'+str(i)]=directions[i,0]
    return result

class Audit:
    def __init__(self):
        self.last=-float('inf')
        self.pub=rospy.Publisher('/scan_geometry/observability',DiagnosticArray,queue_size=5)
        rospy.Subscriber('/sim/lidar',PointCloud2,self.cloud,queue_size=1)

    def cloud(self,msg):
        now=msg.header.stamp.to_sec()
        if now-self.last<.45: return
        self.last=now
        fields={f.name:f.offset for f in msg.fields}
        dtype=np.dtype(dict(names=['x','y','z'],formats=[('>f4' if msg.is_bigendian else '<f4')]*3,offsets=[fields[n] for n in ('x','y','z')],itemsize=msg.point_step))
        raw=np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,strides=(msg.row_step,msg.point_step)).ravel()
        points=np.column_stack([raw[n] for n in ('x','y','z')]).astype(np.float64)
        result=geometry(points[np.isfinite(points).all(axis=1)])
        status=DiagnosticStatus(name='scan_geometry/translation',hardware_id='lidar',level=DiagnosticStatus.OK,message='Supported scan PCA normals; conditional translation geometry only')
        if result is None:
            status.level=DiagnosticStatus.ERROR; status.message='Insufficient supported plane neighbourhoods'
        else:
            status.values=[KeyValue(key=k,value=format(float(v),'.16g')) for k,v in result.items()]
        self.pub.publish(DiagnosticArray(header=msg.header,status=[status]))

# ==========================================================================
# 2. Timestamp-aligned recorder and input hashes
# ==========================================================================

class Collector:
    def __init__(self):
        self.hashes={k:hashlib.sha256() for k in ('imu','lidar')}
        self.audit_rows=[]; self.gt=[]; self.lio=[]; self.imu_rows=[]; self.attitude_rows=[]; self.rows=[]; self.raw_rows=[]; self.elapsed=-1.
        self.counts=dict(scans=0,imu=0,invalid_geometry=0)
        self.max_scan_range=None
        self.subscribers=[]
        self.subscribers.append(rospy.Subscriber('/sim/ground_truth',Odometry,lambda m:self.gt.append((m.header.stamp.to_sec(),m.pose.pose.position.x,m.pose.pose.position.y,m.pose.pose.position.z)),queue_size=1000))
        self.subscribers.append(rospy.Subscriber('/Odometry',Odometry,lambda m:self.lio.append((m.header.stamp.to_sec(),m.pose.pose.position.x,m.pose.pose.position.y,m.pose.pose.position.z)),queue_size=100))
        self.subscribers.append(rospy.Subscriber('/fast_lio/update_audit',DiagnosticArray,self.audit,queue_size=1000))
        self.subscribers.append(rospy.Subscriber('/fast_lio/observability',DiagnosticArray,lambda m:self.geometry(m,True),queue_size=100))
        self.subscribers.append(rospy.Subscriber('/scan_geometry/observability',DiagnosticArray,lambda m:self.geometry(m,False),queue_size=100))
        self.subscribers.append(rospy.Subscriber('/sim/probe_elapsed',Float64,lambda m:setattr(self,'elapsed',m.data),queue_size=1))
        self.subscribers.append(rospy.Subscriber('/sim/lidar',PointCloud2,self.cloud,queue_size=2))
        self.subscribers.append(rospy.Subscriber('/sim/imu',Imu,self.imu,queue_size=1000))
        self.subscribers.append(rospy.Subscriber('/sim/ground_truth',Odometry,lambda m:self.attitude_rows.append((m.header.stamp.to_sec(),m.pose.pose.orientation.z,m.pose.pose.orientation.w)),queue_size=1000))

    def audit(self,m):
        for status in m.status:
            row={v.key:float(v.value) for v in status.values}
            row['stamp']=m.header.stamp.to_sec()
            self.audit_rows.append(row)
        rospy.set_param('/ablation/last_audit_stamp',m.header.stamp.to_sec())

    def imu(self,m):
        stream=io.BytesIO(); m.serialize(stream); self.hashes['imu'].update(stream.getvalue())
        self.counts['imu']+=1
        self.imu_rows.append((m.header.stamp.to_sec(),m.linear_acceleration.x,m.linear_acceleration.y,m.linear_acceleration.z,m.angular_velocity.z,m.angular_velocity.x,m.angular_velocity.y))

    def cloud(self,msg):
        stream=io.BytesIO(); msg.serialize(stream); self.hashes['lidar'].update(stream.getvalue())
        self.counts['scans']+=1
        if self.max_scan_range is None and msg.width*msg.height:
            from sensor_msgs import point_cloud2
            pts=np.array(list(point_cloud2.read_points(msg,field_names=('x','y','z'),skip_nans=True)))
            if len(pts): self.max_scan_range=float(np.linalg.norm(pts,axis=1).max())

    def geometry(self,msg,raw):
        for status in msg.status:
            if status.name not in ('fast_lio/translation_geometry','scan_geometry/translation'): continue
            row={v.key:float(v.value) for v in status.values}
            if status.level==2 or 'translation_ratio' not in row:
                self.counts['invalid_geometry']+=1; continue
            row['stamp']=msg.header.stamp.to_sec()
            (self.raw_rows if raw else self.rows).append(row)

    def save(self,output):
        output=Path(output); output.mkdir(parents=True,exist_ok=True)
        start=rospy.get_param('/experiment/probe_start',None)
        gt,lio=np.array(self.gt),np.array(self.lio)
        rows=list(self.rows)
        for row in rows+self.raw_rows: row['elapsed_s']=row['stamp']-start if start else -1.
        for name,data,fields in [('update_audit.csv',self.audit_rows,None),('imu.csv',self.imu_rows,['stamp','ax','ay','az','wz','wx','wy']),('attitude.csv',self.attitude_rows,['stamp','qz','qw']),('geometry.csv',rows,None),('lio_geometry.csv',list(self.raw_rows),None),('ground_truth.csv',self.gt,['stamp','x','y','z']),('lio.csv',self.lio,['stamp','x','y','z'])]:
            with (output/name).open('w') as f:
                if fields is None:
                    if data:
                        writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
                else:
                    writer=csv.writer(f); writer.writerow(fields); writer.writerows(data)
        trajectory=rospy.get_param('/experiment/trajectory',dict(distance=8.,duration=20.,dwell=3.,heading_degrees=0.))
        eval_start=trajectory['dwell']+1.;eval_end=trajectory['dwell']+trajectory['duration']-1.
        selected=[r for r in rows if eval_start<=r['elapsed_s']<=eval_end]
        errors=[]
        if start and len(gt)>1 and len(lio)>1:
            for t,x,y,z in lio:
                if not (eval_start<=t-start<=eval_end and gt[0,0]<=t<=gt[-1,0]): continue
                truth=np.array([np.interp(t,gt[:,0],gt[:,i]) for i in range(1,4)])-[0,0,1.5]
                errors.append(np.array([x,y,z])-truth)
        length=rospy.get_param('/experiment/scene/length',80.)
        angle=np.deg2rad(trajectory['heading_degrees'])
        longitudinal=gt[:,1]*np.cos(angle)+gt[:,2]*np.sin(angle) if len(gt) else []
        summary=dict(adaptive_gate=rospy.get_param('/degeneracy/enabled',False),input_sha256={k:v.hexdigest() for k,v in self.hashes.items()},suppress_corridor_x_lidar=rospy.get_param('/ablation/suppress_corridor_x_lidar',False),yaw=rospy.get_param('/experiment/yaw',{'mode':'none'}),completed=self.elapsed>=trajectory['dwell']+trajectory['duration']+3.,scene=rospy.get_param('/experiment/scene',{}),counts=self.counts,evaluation_frames=len(selected),
            evaluation_interval_s=[eval_start,eval_end],max_observed_scan_range_m=self.max_scan_range,
            min_distance_to_end_walls_m=float(min(np.min(longitudinal)+length/2,length/2-np.max(longitudinal))) if len(gt) else None,
            acc_bias_x_m_s2=rospy.get_param('/experiment/acc_bias_x',0.),renderer=rospy.get_param('/experiment/renderer','marsim'),sensor_model='15m range, 360deg horizontal, 90deg vertical, instantaneous scans; IMU model in imu_model',
            imu_model=rospy.get_param('/experiment/imu_model',{'profile':'ideal_legacy'}),
            inertial_coupling_guard=rospy.get_param('/degeneracy/guard_inertial_updates',False),
            imu_init_seconds=rospy.get_param('/mapping/imu_init_seconds',0.),
            trajectory=trajectory,
            geometry_metric='Mean PCA normal outer product from measured sensor-frame scans. 30 neighbours; 0.8m radius; reject line-like and non-planar support. Conditional translation geometry, fixed rotation; eigenvalues ascending. Axes are SENSOR-frame axes; when turning, sensor x does not remain corridor x. Eigenvalue ratio is rotation invariant.')
        if selected:
            for key in ['translation_ratio','eigenvalue_0','eigenvalue_1','eigenvalue_2','axis_information_0','axis_information_1','axis_information_2','matched_points']:
                summary[key+'_median']=float(np.median([r[key] for r in selected]))
            summary['weak_axis_alignment_sensor_x_median']=float(np.median([abs(r['weak_direction_0']) for r in selected]))
        if selected and summary['yaw']['mode']=='none' and abs(trajectory['heading_degrees'])<1e-9:
            summary['weak_axis_alignment_x_median']=summary['weak_axis_alignment_sensor_x_median']
        if errors:
            errors=np.array(errors)
            summary['position_rmse_m']=float(np.sqrt(np.mean(np.sum(errors**2,axis=1))))
            summary['axis_rmse_m']=np.sqrt(np.mean(errors**2,axis=0)).tolist()
        if start and len(gt)>1 and len(lio)>1:
            t,x,y,z=lio[-1]
            truth=np.array([np.interp(t,gt[:,0],gt[:,i]) for i in range(1,4)])-[0,0,1.5]
            summary['endpoint_error_m']=float(np.linalg.norm(np.array([x,y,z])-truth))
            summary['endpoint_estimated_x_m']=float(x)
            summary['endpoint_reference_x_m']=float(truth[0])
        summary['independent_geometry_audit']=rospy.get_param('/ablation/independent_audit',True)
        summary['evaluation_state_frames']=sum(eval_start<=r['stamp']-start<=eval_end for r in self.audit_rows) if start else 0
        (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
        return summary

def collect_main(argv):
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True); parser.add_argument('--timeout',type=float,default=65)
    parser.add_argument('--completion-param',default=None)
    args=parser.parse_args(rospy.myargv(argv=[sys.argv[0]]+argv)[1:]); rospy.init_node('collect_corridor',anonymous=True)
    collector=Collector(); deadline=time.monotonic()+args.timeout
    def finished():
        return rospy.get_param(args.completion_param,False) if args.completion_param else collector.elapsed>=sum(rospy.get_param('/experiment/trajectory/'+k,v) for k,v in [('dwell',3.),('duration',20.)])+3.
    while not rospy.is_shutdown() and time.monotonic()<deadline and not finished(): time.sleep(.05)
    for subscription in collector.subscribers: subscription.unregister()
    result=collector.save(args.output)
    frames=result['evaluation_frames'] if result['independent_geometry_audit'] else result['evaluation_state_frames']
    raise SystemExit(0 if result['completed'] and frames>=25 else 1)


# ==========================================================================
# 3. Independent recorded-IMU integration and paired filter-state analysis
# ==========================================================================

def integrate_imu(imu):
    """Uncorrected 3D inertial integration, zero initial pose/velocity and biases.

    Old CSV files lacking wx/wy are interpreted as zero roll/pitch rates.
    This evaluator never subtracts the simulated bias truth.
    """
    result=[];p=np.zeros(3);v=np.zeros(3);rotation=np.eye(3)
    result.append([imu['stamp'][0],*p,*v,0.])
    for a,b in zip(imu[:-1],imu[1:]):
        dt=b['stamp']-a['stamp']
        if dt<=0 or dt>.1:raise ValueError('Non-monotonic IMU or gap over 0.1 s')
        rate=np.array([.5*(a[k]+b[k]) if k in imu.dtype.names else 0. for k in ('wx','wy','wz')])
        mid=rotation@Rotation.from_rotvec(.5*rate*dt).as_matrix()
        f=np.array([.5*(a[k]+b[k]) for k in ('ax','ay','az')])
        acc=mid@f-[0.,0.,9.81]
        p=p+v*dt+.5*acc*dt*dt;v=v+acc*dt
        rotation=rotation@Rotation.from_rotvec(rate*dt).as_matrix()
        result.append([b['stamp'],*p,*v,np.arctan2(rotation[1,0],rotation[0,0])])
    return np.asarray(result)


def analyze(folder):
    folder=Path(folder)
    load=lambda name:np.atleast_1d(np.genfromtxt(str(folder/name),delimiter=',',names=True))
    imu=load('imu.csv'); gt=load('ground_truth.csv'); audit=load('update_audit.csv')
    geometry=load('geometry.csv'); start=geometry['stamp'][0]-geometry['elapsed_s'][0]
    integrated=integrate_imu(imu)
    np.savetxt(str(folder/'imu_integrated.csv'),integrated,delimiter=',',header='stamp,x,y,z,vx,vy,vz,yaw',comments='')
    t=audit['stamp']-start
    prediction_gain=audit['pre_velocity_0'][1:]-audit['post_velocity_0'][:-1]
    correction=audit['post_velocity_0']-audit['pre_velocity_0']
    positive=(t[1:]>=3)&(t[1:]<=13)
    report=dict(
        integrator_assumptions='Recorded IMU only, zero initial position/velocity/yaw and bias, gravity 9.81; yaw-only probe. No reference attitude or position used for integration.',
        prediction_caveat='Each LIO prediction starts from previous corrected state. It is NOT an independent IMU-only trajectory.',
        samples=dict(imu=len(imu),paired_updates=len(audit)),
        reference_final_x_m=float(gt['x'][-1]),imu_only_final_x_m=float(integrated[-1,1]),
        lio_prediction_final_x_m=float(audit['pre_position_0'][-1]),lio_posterior_final_x_m=float(audit['post_position_0'][-1]),
        max_abs_prediction_x_m=float(np.max(np.abs(audit['pre_position_0']))),
        max_abs_posterior_x_m=float(np.max(np.abs(audit['post_position_0']))),
        acceleration_half_interval_s=[3,13],
        summed_prediction_velocity_gain_x_m_s=float(np.sum(prediction_gain[positive])),
        summed_lidar_velocity_correction_x_m_s=float(np.sum(correction[1:][positive])),
        max_abs_update_position_correction_x_m=float(np.max(np.abs(audit['post_position_0']-audit['pre_position_0']))),
        imu_max_gap_s=float(np.max(np.diff(imu['stamp']))))
    (folder/'update_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
    axes[0].plot(gt['stamp']-start,gt['x'],'k--',label='Reference (evaluation only)')
    axes[0].plot(integrated[:,0]-start,integrated[:,1],label='Independent recorded-IMU integration')
    axes[0].plot(t,audit['pre_position_0'],label='LIO prediction (inherits prior corrections)')
    axes[0].plot(t,audit['post_position_0'],label='LIO posterior')
    axes[0].set_ylabel('Corridor x (m)')
    axes[1].plot(integrated[:,0]-start,integrated[:,4],label='IMU-only vx')
    axes[1].plot(t,audit['pre_velocity_0'],label='LIO predicted vx')
    axes[1].plot(t,audit['post_velocity_0'],label='LIO posterior vx')
    axes[1].set_ylabel('Velocity x (m/s)')
    axes[2].plot(t[1:],prediction_gain,label='Prediction velocity gain since previous posterior')
    axes[2].plot(t,correction,label='LiDAR update velocity correction')
    axes[2].set_ylabel('Per-scan delta vx (m/s)');axes[2].set_xlabel('Time after initialization (s)')
    for ax in axes: ax.grid(alpha=.3);ax.legend(fontsize=8);ax.set_xlim(0,26)
    fig.tight_layout();fig.savefig(str(folder/'update_analysis.png'),dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2))
    return report

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    alias={'scan_geometry.py':'audit','collect_corridor.py':'collect',
           'analyze_update_audit.py':'analyze'}.get(Path(sys.argv[0]).name)
    command=alias or (argv.pop(0) if argv else 'help')
    if command=='audit':
        rospy.init_node('scan_geometry');node=Audit();rospy.spin()
    elif command=='collect':collect_main(argv)
    elif command=='analyze':
        parser=argparse.ArgumentParser(description='Offline recorded IMU/update audit')
        parser.add_argument('folder');args=parser.parse_args(argv);analyze(args.folder)
    elif command in ('help','-h','--help'):
        print(__doc__)
    else:raise SystemExit('Unknown diagnostic command: '+command)


if __name__=='__main__':main()
