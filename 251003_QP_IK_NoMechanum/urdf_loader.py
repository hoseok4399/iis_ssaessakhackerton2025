# urdf_loader.py
# ── 파이썬 3.12 대비 레거시 패치 (urdfpy 내부 요구) ───────────
import collections, collections.abc
collections.Mapping   = collections.abc.Mapping
collections.Set       = collections.abc.Set
collections.Iterable  = collections.abc.Iterable
import fractions, math, numpy as _np
fractions.gcd = math.gcd
_np.float_ = _np.float64; _np.float = float; _np.int = int; _np.int_ = _np.int64
# ── 라이브러리 ────────────────────────────────────────────────
import numpy as np
from urdfpy import URDF

class Robot:
    """URDF + joint‑chain + 한계 배열(lows, highs)"""
    def __init__(self, urdf: URDF, joint_chain):
        self.urdf         = urdf
        self.joint_chain  = joint_chain               # ['joint0', …]
        self.dof          = len(joint_chain)
        self.joints       = [urdf.joint_map[n] for n in joint_chain]
        self.lows  = np.array([j.limit.lower if j.limit else -np.inf for j in self.joints])
        self.highs = np.array([j.limit.upper if j.limit else  np.inf for j in self.joints])

def load_robot(path: str, base_link: str, tip_link: str) -> Robot:
    """xacro/urdf 파일에서 base→tip 시리얼 체인만 뽑아 Robot 객체 반환"""
    urdf = URDF.load(path)

    # 부모→자식 조인트 맵
    child_map = {}
    for j in urdf.joints:
        child_map.setdefault(j.parent, []).append(j.name)

    # DFS 로 joint 이름 나열
    chain = []
    def dfs(link):
        if link == tip_link:
            return True
        for jn in child_map.get(link, []):
            if dfs(urdf.joint_map[jn].child):
                chain.insert(0, jn)
                return True
        return False
    if not dfs(base_link):
        raise ValueError(f"'{base_link}' → '{tip_link}' 경로가 없습니다.")
    # fixed 는 FK 에 포함되지만 IK 변수 아님 → 제외
    chain = [jn for jn in chain if urdf.joint_map[jn].joint_type in ('revolute','prismatic')]
    return Robot(urdf, chain)