# collision_points.py
"""
URDF 의 <collision> box 들을 훑어 각 링크당 표면 샘플점을 생성한다.
샘플 = (pinocchio_frame_id, p_local (3,), margin)
"""
from typing import List, Tuple
import numpy as np, pinocchio as pin

Sample = Tuple[int, np.ndarray, float]


def generate_link_samples(pin_robot, urdf_robot, margin=0.005) -> List[Sample]:
    """
    Parameters
    ----------
    pin_robot  : robot_pin.PinRobot
    urdf_robot : urdfpy.URDF
    margin     : 각 샘플점에 추가 안전 여유 (m)

    Returns
    -------
    samples : list[Sample]
    """
    samples: List[Sample] = []
    model = pin_robot.model

    # link‑name → pinocchio frame‑id (BODY frame)
    link2fid = {f.name: i for i, f in enumerate(model.frames)
                if f.type == pin.FrameType.BODY}

    for link in urdf_robot.links:
        fid = link2fid.get(link.name)
        if fid is None:
            continue

        for col in link.collisions:
            geom = col.geometry
            if geom.box is None:                # mesh / sphere 무시
                continue

            sx, sy, sz = geom.box.size
            h = np.array([sx, sy, sz]) * 0.5
            To = col.origin                     # 4×4 local pose

            # 6면 × (중심+4모서리) = 10점
            face_axes = [(0, 1, 2), (1, 0, 2), (2, 0, 1)]  # ±x, ±y, ±z
            for ax, ay, az in face_axes:
                for s in (+1, -1):              # ± face
                    # 중심
                    p = To[:3, 3] + s * h[ax] * To[:3, ax]
                    samples.append((fid, p.copy(), margin))
                    # 모서리 네 군데
                    for sy_ in (+1, -1):
                        for sz_ in (+1, -1):
                            if ay == az:
                                continue
                            p_corner = (p + sy_ * h[ay] * To[:3, ay]
                                          + sz_ * h[az] * To[:3, az])
                            samples.append((fid, p_corner.copy(), margin))

    return samples