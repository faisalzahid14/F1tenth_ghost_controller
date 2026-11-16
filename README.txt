FAISAL LEVINE_OBS SHOOTING MPC v1.7 — EXPERIMENTAL ROS CANDIDATE

Separate package: faisal_obs_mpc. Your v1.5 faisal_obs_attack and v1.6
faisal_obs_predictive folders remain untouched. No6second result was achieved.
Selected new candidate: six nominal native timed laps8.58–8.64s, zero native
collision flags. Six20ms-delay/noise and six10–20ms-jitter/noise runs also passed.
These are headless simulated seconds, NOT verified ROS/official race-monitor
results. The user's previous v1.5 ROS screenshot showed one9.420s lap.

WHAT IS DIFFERENT
We compared adaptive geometric preview, Stanley, trajectory-feedforward/L1
correction, the previous augmented LQR, and nonlinear sampling/shooting MPC.
The geometric alternatives collided in the tested fast settings. The selected
MPC uses the same original verified levine_obs trajectory as v1.5/v1.6.

MPC optimizes eight future steering commands, each40ms apart, over a320ms
horizon, replanning every20ms. Two cross-entropy iterations with48 candidates
use the previous optimized sequence and a delay-aware LQR feedback seed.
Rollouts include nonlinear planar motion, dynamic yaw/slip tire states,
longitudinal load transfer, steering servo/rate limits, and input transport.
They use10ms integration/footprint checks, a10ms rollout delay assumption, and
a separate20ms command-history steering observer corrected from measured motion.
This is a finite-sample local optimizer, not a globally optimal NMPC solver.

Steering commands obey+/-0.4189rad and3rad/s command slew; native servo bounds
remain unchanged. A25-point body footprint is checked against the static map:
6cm is the soft clearance target,2.5cm the model feasibility threshold. If no
sampled candidate meets that threshold, the shared layer requests zero speed.
Those are MODEL margins, NOT guaranteed true clearance. Measured native sampled
clearance fell to~1.4cm in a delayed case. The remaining model error matters.
The reference still governs speed/acceleration; this is steering MPC, not joint
online speed/steering optimization. Max speed setpoint12m/s, factor1.0, native
measured rear-speed peak~10.02m/s. Setpoint and measured speed are different.
Independent live LiDAR and tracking protections are retained, including the
unchanged1.4m/s^2 LiDAR braking assumption and raw close/front obstacle checks.
No online detour planner for newly moved obstacles was added: it can brake/stop.

RUNTIME / WARMUP
The hot MPC preparation/rollout/search kernels are compiled with Numba before
subscriptions, timer, or any nonzero drive command is created. First launch can
therefore take several seconds. Cached launches are faster. Measured host median
MPC compute time~1.6ms,95th-percentile~4ms; these are NOT laptop timing guarantees.
Numba is already a dependency of the committee-pinned Gym. Tested here with
Numba0.68.1 and Python3.12. The helper explicitly uses the official virtualenv
Python so the controller resolves the same NumPy/Numba environment.

INSTALL
Stop the old controller and simulator. Keep only one /drive publisher.
unzip -o ~/Downloads/faisal_obs_mpc_v1_7.zip -d ~/controller_ws/src/
source /opt/ros/jazzy/setup.bash
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/.venv/bin/activate
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/install/setup.bash
python -c 'import numba; print(numba.__version__)'
cd ~/controller_ws
colcon build --packages-select faisal_obs_mpc --symlink-install

If the import command reports Numba missing, in that SAME activated virtualenv:
python -m pip install 'numba>=0.59'
Then build/run. Do not install it into a different interpreter or change the
organizer's physics packages/parameters to improve the reported lap time.

Terminal1, fresh levine_obs practice simulation:
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh sim
Terminal2, selected new MPC candidate:
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh controller
Startup must say v1.7; profile=mpc. Allow first-launch compilation to finish.

Other supported profiles, after stopping the current controller/resetting:
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh controller --ros-args -p profile:=predictive
bash ~/controller_ws/src/faisal_obs_mpc/run_practice.sh controller --ros-args -p profile:=stable
predictive retains v1.6-style augmented LQR/factor.95; stable uses regular
v1.5-style feedback/factor.90. Failed geometric comparators are validation-only.
The user's untouched v1.5 fallback remains:
bash ~/controller_ws/src/faisal_obs_attack/run_practice.sh controller

WATCHDOG AND LIMITS
A control interval above50ms, data age above100ms or invalid state after motion
latches a zero-speed request. Reset simulation and restart the controller before
continuing. It does not automatically resume with stale observer history.
A zero-speed request cannot stop a moving car instantaneously.
A30ms command-delay test COLLIDED after one timed lap. Robustness beyond the
specified0–20ms tests has not been established. Small actual/model clearances,
unknown grip and real ROS jitter are material limitations. No unbeatable,
collision-free or winning guarantee is made.
Exact original levine_obs map and pinned simulator only. Checksums reject changed
reference/map assets. Simulation calibration must not be transferred unchanged
to a physical vehicle. Official attempts must follow organizer launch/rules.
No official map, dynamics, tire parameters, contact checker or scoring is edited.

LOGS
~/Downloads/faisal_race_logs/mpc_*.csv
Includes MPC predicted cost/clearance, compute time, observer steering, actual
motion, sensor ages and total control time. Upload the latest CSV plus three
complete ROS timed laps and the collision count after testing.

VALIDATION
56 unit tests passed, plus baseline/new-profile ROS adapter stubs. ROS transport
and actual colcon/laptop execution were not available in this environment.
From the source package, in an interpreter with NumPy+Numba:
python -m unittest discover -s test -v
python validation/check_wiring.py
python validation/check_attack_wiring.py
With committee-pinned F110Env installed:
python validation/validate_profiles.py --profile mpc --laps 6 --seed 99 --noise .01
python validation/validate_profiles.py --profile mpc --laps 6 --seed 202 --delay 2 --noise .02
python validation/validate_profiles.py --profile mpc --laps 6 --seed 77 --delay 1 --jitter-steps 1 --noise .02
python validation/test_unexpected_barrier.py --delay 2
Backend commit ec3b1a4693ed20317e42e57a9454d94b824cec81,10ms physics,
20ms controller,819-beam LiDAR. Contacts are checked at every physics step,
including out laps. Artificial barrier testing changes only the in-memory test
scene; it is not counted as an official-map racing lap.
Raw experiments include failed development revisions, not all reproducible with
the final kernel. release_mpc_* and paired_lqr100_delay are the final comparison.
Failed faster reference plans remain archived, not selectable by ROS profiles.
