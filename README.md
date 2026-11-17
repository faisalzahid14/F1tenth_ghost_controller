# Levine obstacle MPC controller

## Official run

- Package: `faisal_obs_mpc`
- Command: `ros2 run faisal_obs_mpc controller`
- Extra arguments: none; the default profile is `mpc` on `levine_obs`.
- Map it is built for: `levine_obs`
- Uses LiDAR: yes, subscribes to `/scan`
- Branch or tag to race: `main`
- Startup time before the car moves: several seconds for first-run Numba compilation, then it waits for fresh odometry and LiDAR. About 5 seconds is an estimate, not a measured guarantee.
- Maximum speed setpoint the controller may request: `12 m/s` (the simulator may measure a lower actual speed).

The official platform clones this repository, builds it with `colcon build --symlink-install`, starts its own simulator, then runs the command above. The repository root is the ROS package. Do not use `run_practice.sh` or `practice_sim.launch.py` as the official controller entry point; those start a separate practice setup.

The controller subscribes to `/ego_racecar/odom` and `/scan` and publishes `AckermannDriveStamped` on `/drive`. Route and clearance files are installed with the package and located through the ROS package index. Telemetry is off by default; you can enable it in practice with `--ros-args -p telemetry_file:=/path/to/log.csv`.

The practice instructions below run the `faisal_obs_mpc` ROS 2 package on the `levine_obs` map. The default `mpc` profile is a steering controller with a precomputed route and LiDAR protection.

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

The organizer's clean build needs no manual install step because its simulator environment already provides NumPy and Numba. For personal practice only, if Numba is missing from your local virtual environment, run `python -m pip install 'numba>=0.59'` there and repeat the build. If `colcon` cannot find the package, check that `~/controller_ws/src/faisal_obs_mpc/package.xml` exists.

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

If the controller waits for sensors, check that the simulator is running and both terminals use the same ROS domain. If it reports a changed trajectory asset, restore the original `data/` and `routes/` files. After a watchdog stop caused by stale data or a long control interval, reset the simulator and restart the controller; it does not resume automatically. Telemetry is off by default; set `telemetry_file` to an absolute output path if you want a CSV log.

## Scope and measured results

This release supports only the original `levine_obs` map and simulator setup. It can brake for an unexpected obstacle but does not plan a new route around one. The six nominal laps reported in [BENCHMARKS.txt](BENCHMARKS.txt) took 8.58–8.64 seconds in a **headless native simulation**, with zero recorded collision flags. These are not verified ROS or official race-monitor lap times. A 30 ms command-delay test collided, so check performance in your own ROS setup before relying on it.

### Local ROS three-lap check (17 November 2026)

With the competition simulator's `f1tenth_gym_ros` bridge on `maps/levine_obs`, its standard start pose `(-12, 0, 0)`, the installed `race_monitor`, and the official controller command above, the out-lap completed and the monitor recorded three timed laps: **8.610 s, 8.700 s, and 8.430 s**. No collision events were recorded in the monitor log, and the controller remained running through lap 3. The best recorded lap was **8.430 s**. This was a local ROS reproduction, not a run on the organizer's automated race platform.

A second check used a fresh GitHub clone and the submission guide's `competition_sim_launch.py map_path:=maps/levine_obs` command. Plain `colcon build --symlink-install` passed; `ros2 run faisal_obs_mpc controller` completed the out-lap and timed laps of **8.610 s, 8.610 s, and 8.590 s**, with no collision events in the race monitor. RViz could not render in the headless test session, but the simulator, monitor, and controller continued through lap 3. This also was a local check, not an organizer-scored attempt.

### Repeatability check (17 November 2026)

Across five independent local ROS attempts on `levine_obs` from the standard start pose, **four completed the out-lap and three timed laps without recorded collisions; one recorded a collision after the out-lap and did not complete three timed laps**. In the failed attempt, LiDAR subsequently requested a stop and the controller later latched a missed-control-deadline stop. The log does not establish the contact's root cause. These results do not support a collision-free guarantee for an organizer run.
