#!/usr/bin/env bash
set -e
NAV_WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "$(basename -- "$0")" in
  run_normal.sh) NAV_COMMAND=normal ;;
  run_corridor.sh) NAV_COMMAND=corridor ;;
  compare_corridors.sh) NAV_COMMAND=experiment; set -- geometry "$@" ;;
  *) NAV_COMMAND="${1:-help}"; if (( $# )); then shift; fi ;;
esac
if [[ "$NAV_COMMAND" == help || "$NAV_COMMAND" == --help || "$NAV_COMMAND" == -h ]]; then
  cat <<'HELP'
Usage: ~/nav_ws/nav.sh COMMAND [arguments]
  build                     Build the catkin workspace
  test                      Run C++ algorithm invariants and Python sensor tests
  transition [ROS arguments] Entrance -> smooth/structured channel -> exit; preview first
  collaboration [ROS args]  Independent localization/planning validation, learning OFF
  collaboration-experiment --output DIR  Run normal/smooth closed-loop pair
  normal [ROS arguments]    Normal closed-loop navigation
  corridor [ROS arguments]  General corridor experiment (baseline by default)
  demo [ROS arguments]      Automatic 45-degree smooth-to-column demonstration
  experiment COMMAND ...    auto | axial | geometry | imu-audit | inertial
  diagnostics COMMAND ...   audit | collect --output DIR | analyze DIR
  learning COMMAND ...      freeze | record | replay | export | prepare | split | train | evaluate | direction-audit | online | smoke
Guide: ~/nav_ws/README.txt
HELP
  exit 0
fi
if [[ "$NAV_COMMAND" == learning ]]; then
  # Offline tools need neither catkin build nor a running ROS master.
  exec env PYTHONPATH="$NAV_WORKSPACE${PYTHONPATH:+:$PYTHONPATH}" python3 -m learning_compensation "$@"
fi
nav_source_environment() {
  source /opt/ros/noetic/setup.bash
  if [[ "$NAV_COMMAND" != build ]]; then
    source "$NAV_WORKSPACE/devel/setup.bash"
  fi
}
nav_source_environment
if [[ "$NAV_COMMAND" == build ]]; then
  exec catkin_make -C "$NAV_WORKSPACE" -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -j4 -l4 "$@"
fi
export OMP_NUM_THREADS=4
case "$NAV_COMMAND" in
  collaboration-experiment)
    exec /usr/bin/python3 "$NAV_WORKSPACE/src/lidar_nav_sim/scripts/collaboration/run_experiments.py" "$@" ;;
  collaboration)
    COLLAB_RUN_DIR="$NAV_WORKSPACE/runs/collaboration_$(date +%Y%m%d_%H%M%S_%N)"
    mkdir -p "$COLLAB_RUN_DIR/lio"
    exec roslaunch lidar_nav_sim collaboration.launch output_dir:="$COLLAB_RUN_DIR" "$@" ;;
  transition)
    TRANSITION_RUN_DIR="$NAV_WORKSPACE/runs/transition_$(date +%Y%m%d_%H%M%S_%N)"
    mkdir -p "$TRANSITION_RUN_DIR/lio"
    exec roslaunch lidar_nav_sim transition.launch output_dir:="$TRANSITION_RUN_DIR" "$@" ;;
  normal) exec roslaunch lidar_nav_sim normal.launch "$@" ;;
  corridor) exec roslaunch lidar_nav_sim corridor_probe.launch "$@" ;;
  demo) exec roslaunch lidar_nav_sim corridor_probe.launch adaptive_gate:=true heading_degrees:=45 length:=120 pillars:=true pillar_start:=18 distance:=32 duration:=40 "$@" ;;
  experiment) exec rosrun lidar_nav_sim experiments.py "$@" ;;
  diagnostics) exec rosrun lidar_nav_sim diagnostics.py "$@" ;;
  test)
    cmake --build "$NAV_WORKSPACE/build" --target check_degeneracy -- -j2
    exec /usr/bin/python3 "$NAV_WORKSPACE/src/lidar_nav_sim/tests/test_corridor_geometry.py" "$@"
    ;;
  *) printf 'Unknown command: %s\nRun nav.sh help for commands.\n' "$NAV_COMMAND" >&2; exit 2 ;;
esac
