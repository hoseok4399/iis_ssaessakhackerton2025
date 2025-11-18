# visualize.py
import numpy as np, matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from kinematics import fk
from obstacles  import BoxObstacle

__all__ = ['init_plot', 'update_plot']


# -----------------------------------------------------------------
def _draw_frame(ax, p, R, handles, scale=0.05, colors=('r', 'g', 'b')):
    for i in range(3):
        v = R[:, i] * scale
        if handles[i] is None:
            handles[i] = ax.quiver(*p, *v, color=colors[i])
        else:
            handles[i].remove()
            handles[i] = ax.quiver(*p, *v, color=colors[i])


def _draw_box(ax, obs: BoxObstacle, handle=None, color='k', alpha=0.12):
    h = obs.half
    corners_local = np.array([[x, y, z]
                              for x in (-h[0], h[0])
                              for y in (-h[1], h[1])
                              for z in (-h[2], h[2])])
    corners_world = (obs.R @ corners_local.T).T + obs.c
    faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4],
             [2, 6, 7, 3], [1, 3, 7, 5], [0, 4, 6, 2]]
    verts = [[corners_world[i] for i in f] for f in faces]

    if handle is None:
        poly = Poly3DCollection(verts, alpha=alpha,
                                facecolor=color, edgecolor='none')
        ax.add_collection3d(poly)
        return poly
    else:
        handle.set_verts(verts)
        return handle


def _draw_samples(ax, P, handles=None):
    if handles is None:
        return [ax.scatter(*p, s=6, c='r') for p in P]
    for h, p in zip(handles, P):
        h._offsets3d = ([p[0]], [p[1]], [p[2]])
    return handles


# -----------------------------------------------------------------
def init_plot(robot, q, goal_p, goal_R,
              obstacles, samples):
    T, pts = fk(robot, q)
    pts = np.asarray(pts)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='3d')

    line, = ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                    '-o', lw=2, color='C0')
    ee = ax.scatter(*T[:3, 3], s=60, marker='*', c='m', label='EE')
    goal = ax.scatter(*goal_p, s=60, marker='^', c='c', label='Goal')

    ee_frame = [None, None, None]
    goal_frame = [None, None, None]
    _draw_frame(ax, T[:3, 3], T[:3, :3], ee_frame)
    _draw_frame(ax, goal_p, goal_R, goal_frame, scale=0.06)

    # --- boxes & sample points --------------------------------------
    box_handles = [_draw_box(ax, o) for o in obstacles]

    # world coords of sample points
    P = []
    for fid, p_local, _ in samples:
        oMf = robot.urdf2pin_map[fid] if hasattr(robot, 'urdf2pin_map') else None
    # (robot object passed here is urdf_loader.Robot,
    #  its link positions are updated externally in update_plot)

    sample_handles = _draw_samples(ax, [[0, 0, 0]] * len(samples))  # placeholder

    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim(-0.5, 1); ax.set_ylim(-0.5, 1); ax.set_zlim(0, 1)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.legend(loc='upper left')

    return dict(fig=fig, ax=ax, line=line, ee=ee, goal=goal,
                ee_frame=ee_frame, goal_frame=goal_frame,
                box=box_handles, samp=sample_handles)


def update_plot(robot, q, goal_p, goal_R, h,
                obstacles, samples):
    T, pts = fk(robot, q)
    pts = np.asarray(pts)

    h['line'].set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
    h['ee']._offsets3d = ([T[0, 3]], [T[1, 3]], [T[2, 3]])
    h['goal']._offsets3d = ([goal_p[0]], [goal_p[1]], [goal_p[2]])

    _draw_frame(h['ax'], T[:3, 3], T[:3, :3], h['ee_frame'])
    _draw_frame(h['ax'], goal_p, goal_R, h['goal_frame'], scale=0.06)

    # sample‑point positions
    P = []
    for fid, p_local, _ in samples:
        link_pose = robot.link_fk(fid, q)  # util added below in gui_app
        P.append(link_pose[:3, :3] @ p_local + link_pose[:3, 3])
    _draw_samples(h['ax'], P, h['samp'])

    # (기존 포워드 키네매틱스, 샘플점 업데이트 부분은 동일)
    # ...

    # --- 장애물(box) 동기화 -------------------------------------------
    h['box'] = _update_boxes(h['ax'], obstacles, h['box'])

def _update_boxes(ax, obstacles, handles):
    """
    장애물 개수가 바뀔 수 있으므로 기존 핸들을 재사용하거나 새로 만들고,
    부족/과잉시 제거까지 담당한다.
    """
    # 1) 초과 핸들 제거
    while len(handles) > len(obstacles):
        h = handles.pop()
        h.remove()

    # 2) 기존 핸들 업데이트 / 신규 생성
    for i, obs in enumerate(obstacles):
        if i < len(handles):
            handles[i] = _draw_box(ax, obs, handle=handles[i])
        else:
            handles.append(_draw_box(ax, obs))
    return handles
