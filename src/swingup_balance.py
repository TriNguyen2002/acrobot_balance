import mujoco
import mujoco.viewer
from mujoco.glfw import glfw
import numpy as np
from numpy.linalg import inv
import scipy.linalg
import time
import os

dir = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.join(dir, '../models/doublepend.xml')
def wrapAngle(angle):
    """Wrap angle to the range [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi

def keyCallback(key):
    if chr(key) == ' ':
        global pause
        pause = not pause
        print(f"Simulation {'paused' if pause else 'resumed'}")
    return True

def calculateEnergy(m,d):
    mujoco.mj_energyPos(m, d)  
    mujoco.mj_energyVel(m, d)
    return data.energy[0] + data.energy[1]

def linearization():
    A = np.zeros((2*model.nv, 2*model.nv))
    B = np.zeros((2*model.nv, model.nu)) 

    epsilon = 1e-6
    flg_centered = 1

    mujoco.mjd_transitionFD(model, data, epsilon, flg_centered, A, B, None, None)
    print("A matrix:", A)
    print("B matrix:", B)

    return A, B

def LQRcontroller(model,data):
    '''LQR for balaning'''
    global K
    state_error = np.array([
        wrapAngle(data.qpos[0] - qpos0[0]),
        wrapAngle(data.qpos[1] - qpos0[1]),
        data.qvel[0] - qvel0[0],
        data.qvel[1] - qvel0[1]
    ]).reshape(-1, 1)
    control_signal = -K @ state_error 
    t = np.clip(control_signal, -torque_limit, torque_limit)  
    data.ctrl[0] = t[0, 0] 
    print("LQR mode, state_error:", state_error.flatten())
    if abs(state_error[0]) > q1_threshold and abs(state_error[1]) > q2_threshold:
        global LQR_flag
        LQR_flag = False
    # Uncomment for noise
    tau_disturb_mean = 0
    tau_disturb_dev = 2
    tau_d0 = np.random.normal(tau_disturb_mean,tau_disturb_dev)
    tau_d1 = np.random.normal(tau_disturb_mean,0.25*tau_disturb_dev)
    data.qfrc_applied[0] = tau_d0
    data.qfrc_applied[1] = tau_d1

def SwingUpController(model, data):
    '''SwingUp to pump energy'''
    global previous_torque, LQR_flag
    
    K_swingup = 5.5
    D = 0.4
    filter_ = 0.2
    E_current = calculateEnergy(model, data)
    E_error = desired_energy - E_current

    t = K_swingup * np.sign(E_error) * data.qvel[0] - D * data.qvel[1]
    t = np.clip(t, -10, 10)
    torque = filter_ * previous_torque + (1 - filter_) * t
    previous_torque = torque
    data.ctrl[0] = torque
    print("swing up mode, vel1:", data.qvel[0], "vel2:", data.qvel[1])
    if abs(wrapAngle(data.qpos[0] - qpos0[0])) < q1_threshold and abs(wrapAngle(data.qpos[1] - qpos0[1])) < q2_threshold:
        LQR_flag = True


def mainController(model, data):
    '''Main controller to switch between LQR and SwingUp'''
    global LQR_flag
    if LQR_flag:
        LQRcontroller(model, data)
    else:
        SwingUpController(model, data)

# MuJoCo data structures
model = mujoco.MjModel.from_xml_path(xml_path) 
data = mujoco.MjData(model)               
pause = False  # Global pause 
LQR_flag = False  # Global ctrl switch
q1_threshold = 1.0
q2_threshold = 1.0
previous_torque = 0.0
frame_skip = 4 
dt = model.opt.timestep


mujoco.mj_resetDataKeyframe(model, data, 1)
mujoco.mj_forward(model, data)     
torque_limit = model.actuator_ctrlrange[0, 1]        
mujoco.mj_energyPos(model, data)
mujoco.mj_energyVel(model, data)
desired_energy = data.energy[0] + data.energy[1] 

# Compute LQR gain
A, B = linearization()
# Heavy penalize pos, lightly penalize vel and control
# Reasonings: Q00 = 1/(max q1 diff ^2), Q11 = 1/(max q2 diff^2), Q22 = 1/(max q1 vel^2), Q33 = 1/(max q2 vel^2)
# Q = np.diag([1.0, 1.0, 1.0, 1.0])  
Q = np.diag([33.0, 33.0, 50, 100])
R = np.diag([1])
P = scipy.linalg.solve_discrete_are(A, B, Q, R)
K = inv(B.T @ P @ B + R) @ B.T @ P @ A

qpos0 = data.qpos.copy()  
qvel0 = data.qvel.copy()
ctrl0 = data.ctrl.copy()

print("equilibrium state:", qpos0, qvel0)
print("LQR gain K:", K)

mujoco.set_mjcb_control(mainController)

# reset to zero pos
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data, key_callback=keyCallback) as viewer:
    viewer.cam.distance = 10.0
    viewer.cam.elevation = -20.0
    viewer.cam.azimuth = 0

    step_count = 0
    while viewer.is_running(): 
        if pause:
            time.sleep(0.1)
            continue
        step_start = time.time()

        mujoco.mj_step(model, data)
        step_count += 1
        simulation_time = data.time
        
        if step_count % frame_skip == 0:
            viewer.sync()


        elapsed = time.time() - step_start
        sleep_time = dt - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

