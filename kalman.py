# State vector: [x, y, vx, vy, ax, ay] 
import numpy as np

dt: float = 0.033  # Assuming ~30 FPS, so dt ~ 1/30

F = np.array([[1, 0, dt, 0, 0.5*dt**2, 0],
            [0, 1, 0, dt, 0, 0.5*dt**2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]])

H = np.array([[1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0]])


Q = np.eye(6) * 0.075
R = np.eye(2) * 0.5

def predict(x, P, dt):
    F_dt = F
    
    x_pred = F_dt @ x
    P = F_dt @ P @ F_dt.T + Q
    return x_pred, P

def update(x_pred, P, z):
    y = z - H @ x_pred
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    
    x_upd = x_pred + K @ y
    P_upd = (np.eye(6) - K @ H) @ P
    return x_upd, P_upd

