import numpy as np


class KalmanCV:
    def __init__(self, x, y, q=0.3, r=16.0, dt=1.0):
        self.x = np.array([[x], [y], [0.0], [0.0]])
        self.P = np.diag([r, r, 100.0, 100.0])
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=float)
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=float)
        g = np.array([[dt**4 / 4, 0, dt**3 / 2, 0],
                      [0, dt**4 / 4, 0, dt**3 / 2],
                      [dt**3 / 2, 0, dt**2, 0],
                      [0, dt**3 / 2, 0, dt**2]])
        self.Q = q * g
        self.R = r * np.eye(2)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2, 0].copy()

    def update(self, z):
        z = np.asarray(z, dtype=float).reshape(2, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2, 0].copy()
