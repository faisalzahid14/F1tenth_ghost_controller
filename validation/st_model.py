"""Independent NumPy validation model; ROS/JAX are not required.

ST equations correspond to the MIT-licensed f1tenth/f1tenth_gym backend,
ec3b1a4693ed20317e42e57a9454d94b824cec81, dynamic_models/jax.py.
Integration and actuator lag here are a local approximation, not the full Gym.
State [CoG x, CoG y, steering, speed, yaw, yaw rate, CoG slip].
"""
import math
import numpy as np
from faisal_obs_mpc.map_tracking import LF, LR, MU, CSF, CSR, MASS, INERTIA


def derivative(state, steering_rate, accel):
    x,y,delta,v,yaw,r,beta = state
    length = LF+LR
    if v < .5:
        b = math.atan(math.tan(delta)*LR/length)
        bd = LR/length/(math.cos(delta)**2*(1+(math.tan(delta)*LR/length)**2))*steering_rate
        rd = (accel*math.cos(beta)*math.tan(delta)
              -v*math.sin(beta)*math.tan(delta)*bd
              +v*math.cos(beta)*steering_rate/math.cos(delta)**2)/length
        return np.array([v*math.cos(yaw+b),v*math.sin(yaw+b),steering_rate,
                         accel,v*math.cos(b)*math.tan(delta)/length,rd,bd])
    rear,front = 9.81*LR-accel*.074,9.81*LF+accel*.074
    rd = MU*MASS/(INERTIA*length)*(LF*CSF*rear*delta
         +(LR*CSR*front-LF*CSF*rear)*beta
         -(LF*LF*CSF*rear+LR*LR*CSR*front)*r/v)
    bd = MU/(v*length)*(CSF*rear*delta-(CSR*front+CSF*rear)*beta
         +(CSR*front*LR-CSF*rear*LF)*r/v)-r
    return np.array([v*math.cos(yaw+beta),v*math.sin(yaw+beta),steering_rate,
                     accel,r,rd,bd])


def advance(state, steer_command, speed_command, dt=.02, lag=.08, actuator="slow"):
    # Deliberately slow actuator approximation: bounded speed/steering response.
    # This does not duplicate Gym's action adapters, delay queue or collision code.
    step = .01 if actuator == 'nominal' else .002
    for _ in range(round(dt/step)):
        if actuator == 'nominal':
            # Pinned target-angle and target-speed adapters, held for one
            # 10 ms physics step; same low-speed ST switch and load transfer.
            rate = float(np.clip((steer_command-state[2])*(10*3.2/(2*.4189)),-3.2,3.2))
            error = speed_command-state[3]
            gain = 4.755 if error > 0 else 19.02
            if state[3] <= 0: gain = .951 if error > 0 else 3.804
            upper = 9.51 if state[3] <= 7.319 else 9.51*7.319/state[3]
            accel = float(np.clip(gain*error,-9.51,upper))
        else:
            rate = float(np.clip((steer_command-state[2])/lag,-3.2,3.2))
            accel = float(np.clip((speed_command-state[3])*4.,-1.,.5))
        a = derivative(state,rate,accel)
        b = derivative(state+step*a/2,rate,accel)
        c = derivative(state+step*b/2,rate,accel)
        d = derivative(state+step*c,rate,accel)
        state = state+step*(a+2*b+2*c+d)/6
    return state


def rear_state(state):
    x,y,delta,v,yaw,r,beta = state
    vx,vy = v*math.cos(beta),v*math.sin(beta)-LR*r
    speed = math.hypot(vx,vy)
    slip = math.atan2(vy,vx) if speed >= .5 else 0.
    return (x-LR*math.cos(yaw),y-LR*math.sin(yaw),yaw,speed),slip
