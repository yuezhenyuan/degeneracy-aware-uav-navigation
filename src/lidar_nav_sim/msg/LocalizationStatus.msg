# All vectors/matrices use camera_init unless explicitly marked body.
# Covariance belongs to this scan stamp, NOT a newly propagated IMU-time estimate.
uint8 INVALID=0
uint8 HEALTHY=1
uint8 DEGRADED=2
uint8 RECOVERING=3
std_msgs/Header header
nav_msgs/Odometry odometry
bool geometry_valid
uint8 state
float64[9] reliable_projection
float64[3] eigenvalues
float64[3] gains
float64 geometry_ratio
float64[9] position_covariance
geometry_msgs/Vector3 gyro_bias_body
geometry_msgs/Vector3 acc_bias_body
geometry_msgs/Vector3 gravity_world
