# Karim's setup guide: Levine obstacle MPC controller

This guide runs the `faisal_obs_mpc` ROS 2 package in the competition's on the `levine_obs` map. The default `mpc` profile is a steering controller with a precomputed route, LiDAR protection, and telemetry. Use the organizer's required launch procedure for official attempts.

## Requirements

- Ubuntu environment with **ROS 2 Jazzy** and `colcon`.
- The `CIE-KFUPM-F1tenth-Autonomous-Racing-Competition` repository set up as instructed by the organizers, including `starter_ws/.venv`, a built `starter_ws/install`, `f1tenth_gym_ros`, `competition_bringup`, `race_monitor`, and the `levine_obs` map.
- Python packages `numpy` and `numba>=0.59` in the **starter workspace virtual environment**. The package was tested with Python 3.12 and Numba 0.68.1; use the versions required by your competition checkout.
- Access to the private `faisalzahid14/F1tenth_ghost_controller` repository.

## Get the controller source

The repository root is the ROS package. Clone it under the package name expected by the commands below:

```bash
mkdir -p ~/controller_ws/src
git clone https://github.com/faisalzahid14/F1tenth_ghost_controller.git ~/controller_ws/src/faisal_obs_mpc
```

The cloned directory must contain `package.xml`, `setup.py`, `data/`, `routes/`, `config/`, and `launch/`. Keep those data files together; the controller verifies the route assets at startup.

## Build

```bash
source /opt/ros/jazzy/setup.bash
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/.venv/bin/activate
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/install/setup.bash
python -c 'import numpy, numba; print("NumPy", numpy.__version__, "Numba", numba.__version__)'
cd ~/controller_ws
colcon build --packages-select faisal_obs_mpc --symlink-install
```

If only Numba is missing, run `python -m pip install 'numba>=0.59'` in that activated virtual environment, then repeat the build. If `colcon` cannot find the package, check that `~/controller_ws/src/faisal_obs_mpc/package.xml` exists.

## Run practice

Stop any previous simulator and controller first. Open **two terminals**:

```bash
# Terminal 1: simulator, RViz, and race monitor
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh sim
```

```bash
# Terminal 2: default MPC controller
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh controller
```

The script sources ROS, the competition virtual environment and workspace, and `~/controller_ws/install/setup.bash`. It sets `ROS_DOMAIN_ID=42` and local ROS discovery in both terminals. The first MPC startup may pause for several seconds while Numba compiles its kernels. Wait for the `v1.7; profile=mpc` startup line and fresh odometry and LiDAR. Keep **only one** node publishing `/drive`.

To use a different competition checkout location, set `COMPETITION_REPO` in both terminals before running the script:

```bash
export COMPETITION_REPO=/absolute/path/to/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition
```

## Other controller profiles

Stop the current controller and reset the simulation before switching:

```bash
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh controller --ros-args -p profile:=predictive
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh controller --ros-args -p profile:=stable
```

`mpc` is the default. `predictive` and `stable` are retained comparison profiles. The separate `baseline` executable is available through `bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh baseline`.

## Verify and troubleshoot

From the package directory, with the virtual environment active:

```bash
python -m unittest discover -s test -v
python validation/check_wiring.py
python validation/check_attack_wiring.py
```

If the controller waits for sensors, check that the simulator is running and both terminals use the same ROS domain. If it reports a changed trajectory asset, restore the original `data/` and `routes/` files. After a watchdog stop caused by stale data or a long control interval, reset the simulator and restart the controller; it does not resume automatically. Logs are written under `~/Downloads/faisal_race_logs/attack_*.csv` by default.

## Scope and measured results

This release supports only the original `levine_obs` map and simulator setup. It can brake for an unexpected obstacle but does not plan a new route around one. The six nominal laps reported in [BENCHMARKS.txt](BENCHMARKS.txt) took 8.58–8.64 seconds in a **headless native simulation**, with zero recorded collision flags. These are not verified ROS or official race-monitor lap times. A 30 ms command-delay test collided, so check performance in your own ROS setup before relying on it.
