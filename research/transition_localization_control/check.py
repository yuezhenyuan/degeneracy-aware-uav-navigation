from pathlib import Path
import json,yaml,hashlib
R=Path(__file__).resolve().parent
names=['A_lio','B_accurate','C_consistent']
params={n:yaml.safe_load((R/n/'parameters.yaml').read_text()) for n in names}
base=params[names[0]]
checks={}
for n in names[1:]:
 checks[n+'_ego_parameters_identical']=params[n]['ego_planner_node']==base['ego_planner_node']
 checks[n+'_controller_parameters_identical']=params[n]['so3_control']==base['so3_control']
 checks[n+'_dynamics_parameters_identical']=params[n]['quadrotor']==base['quadrotor']
 for k in ['mapping','degeneracy','preprocess','common']:
  checks[n+'_'+k+'_identical']=params[n][k]==base[k]
for n in names:
 graph=json.loads((R/n/'graph.json').read_text());subs=dict(graph[1]);nav='/lio/odom' if n=='A_lio' else '/control_test/odom';cl='/control_test/cloud_registered' if n=='C_consistent' else '/cloud_registered'
 checks[n+'_planner_odom']=('/ego_planner_node' in subs.get(nav,[]))
 checks[n+'_controller_odom']=('/so3_control' in subs.get(nav,[]))
 checks[n+'_planner_cloud']=('/ego_planner_node' in subs.get(cl,[]))
 checks[n+'_no_reference_map']=not any('/ego_planner_node' in ns for topic,ns in graph[1] if topic.startswith('/transition/reference/'))
 (R/n/'experiment.json').write_text(json.dumps(dict(diagnostic_truth_substitution=n!='A_lio',navigation_odom=nav,navigation_cloud=cl,reference_map_used=False,truth_consumers='B/C diagnostic adapter, sensor generator and evaluation; never FAST-LIO',pointcloud_note='C transforms actual 15 m range/occluded raw scans at EXACT ground-truth timestamps; B/A retain FAST-LIO cloud'),indent=2))
assert all(checks.values()),checks
(R/'checks.json').write_text(json.dumps(checks,indent=2));print('All parameter and graph checks passed:',len(checks))
