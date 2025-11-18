# obstacles.py
import numpy as np
from utility import quat2mat


class BoxObstacle:
    """
    Oriented bounding box (OBB).

    Parameters
    ----------
    center : (3,) world‑frame center
    size   : (3,) full lengths [sx, sy, sz]  (m)
    quat   : (4,) w‑xyz quaternion (world → box rotation)
    """
    def __init__(self, center, size, quat):
        self.c    = np.asarray(center, dtype=float)
        self.half = 0.5 * np.asarray(size, dtype=float)
        self.R    = quat2mat(quat)        # box‑local → world
        self.RT   = self.R.T              # world → box‑local

    # -------------------------------------------------------
    def signed_distance(self, p_w):
        """
        Point‑to‑box signed ‑distance.

        Returns
        -------
        dist : float     (+) outside, (‑) inside, 0 on surface
        n̂    : (3,)     unit normal (world) pointing *outwards*
        """
        p_l = self.RT @ (p_w - self.c)         # world → box‑local
        q   = np.abs(p_l) - self.half          # distances to faces

        d_out = np.maximum(q, 0.0)             # outside component
        d_in  = np.minimum(np.max(q), 0.0)     # penetration depth
        dist  = np.linalg.norm(d_out) + d_in   # signed distance

        # gradient in local frame
        g_l = np.zeros(3)
        if dist > 0:                           # outside
            for i in range(3):
                if q[i] > 0:
                    g_l[i] = np.sign(p_l[i])
        else:                                  # inside
            i = np.argmax(q)                   # least penetration
            g_l[i] = np.sign(p_l[i])

        n_hat = self.R @ g_l
        n_hat /= np.linalg.norm(n_hat)
        return dist, n_hat