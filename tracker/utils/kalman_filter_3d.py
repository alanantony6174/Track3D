import numpy as np
from filterpy.kalman import KalmanFilter


class KalmanFilter3D(object):
    """
    3D Kalman Filter for tracking objects in 3D space.
    The state space is 9-dimensional: (x, y, z, l, w, h, vx, vy, vz)
    The measurement space is 6-dimensional: (x, y, z, l, w, h)
    """

    def __init__(self, bbox3D, ID=None):
        self.initial_pos = bbox3D  # Initial observation [x, y, z, l, w, h]
        self.id = ID
        self.time_since_update = 0
        self.hits = 1  # number of total hits including the first detection

        self.kf = KalmanFilter(dim_x=9, dim_z=6)

        # State transition matrix (F)
        # x' = x + vx, y' = y + vy, z' = z + vz
        # All other states (l, w, h, vx, vy, vz) remain constant (decay=1)
        # x, y, z, l, w, h, vx, vy, vz
        self.kf.F = np.array([
            [1, 0, 0, 0, 0, 0, 1, 0, 0],  # x
            [0, 1, 0, 0, 0, 0, 0, 1, 0],  # y
            [0, 0, 1, 0, 0, 0, 0, 0, 1],  # z
            [0, 0, 0, 1, 0, 0, 0, 0, 0],  # l
            [0, 0, 0, 0, 1, 0, 0, 0, 0],  # w
            [0, 0, 0, 0, 0, 1, 0, 0, 0],  # h
            [0, 0, 0, 0, 0, 0, 1, 0, 0],  # vx
            [0, 0, 0, 0, 0, 0, 0, 1, 0],  # vy
            [0, 0, 0, 0, 0, 0, 0, 0, 1]   # vz
        ])

        # Measurement function (H)
        # We observe (x, y, z, l, w, h) directly
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0]
        ])

        # Initial state uncertainty (P)
        self.kf.P[6:, 6:] *= 1000.  # High uncertainty for initial velocity
        self.kf.P *= 10.

        # Process uncertainty (Q)
        self.kf.Q[6:, 6:] *= 0.01  # Low uncertainty for constant velocity assumption

        # Initialize state
        self.kf.x[:6] = self.initial_pos.reshape((6, 1))

    def predict(self):
        self.kf.predict()

    def update(self, bbox3D):
        self.kf.update(bbox3D)
        
    def get_state(self):
        return self.kf.x.reshape((-1))
    
    def get_velocity(self):
        return self.kf.x[6:]
