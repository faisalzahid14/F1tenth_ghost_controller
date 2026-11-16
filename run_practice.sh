#!/usr/bin/env bash
# Only for unscored practice. Official attempts use organizer launch/configuration.
set -e
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMPETITION_REPO="${COMPETITION_REPO:-$HOME/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition}"
source /opt/ros/jazzy/setup.bash
source "$COMPETITION_REPO/starter_ws/.venv/bin/activate"
source "$COMPETITION_REPO/starter_ws/install/setup.bash"
source "$PACKAGE_DIR/../../install/setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
MODE="${1:-sim}"
if [ "$#" -gt 0 ]; then shift; fi
case "$MODE" in
  sim) exec ros2 launch faisal_obs_mpc practice_sim.launch.py "$@" ;;
  controller) exec "$VIRTUAL_ENV/bin/python" -m faisal_obs_mpc.attack_node "$@" ;;
  baseline) exec ros2 run faisal_obs_mpc baseline "$@" ;;
  *) echo 'Usage: bash run_practice.sh sim|controller|baseline'; exit 2 ;;
esac
