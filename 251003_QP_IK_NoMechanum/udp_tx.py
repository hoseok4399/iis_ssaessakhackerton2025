import socket, struct, numpy as np, os

UNITY_IP   = os.environ.get("UNITY_IP",   "127.0.0.1")
UNITY_PORT = int(os.environ.get("UNITY_PORT", "7000"))

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

def send_cmd(q_cmd: np.ndarray, tau: np.ndarray):
    """
    Unity 측 C# 스크립트가 float32 배열 (q_cmd + tau) 를
    LITTLE‑ENDIAN 으로 해석한다고 가정.
    """
    payload = struct.pack('<'+'f'*len(q_cmd)*2,
                          *(q_cmd.tolist()+tau.tolist()))
    sock.sendto(payload, (UNITY_IP, UNITY_PORT))

def send_cmd2(q_cmd: np.ndarray, tau: np.ndarray,
             ee_pos: np.ndarray, ee_quat: np.ndarray):
    """
    패킷: [ q_cmd(n) | tau(n) | ee_pos(3) | ee_quat(4) ] float32 LE
    """
    payload = np.concatenate([q_cmd, tau, ee_pos, ee_quat]).astype(np.float32)
    sock.sendto(payload.tobytes(), (UNITY_IP, UNITY_PORT))

def send_cmd3(q_cmd: np.ndarray, target_pos: np.ndarray, ee_pos: np.ndarray):
    """
    패킷: [ q_cmd(n) | tau(n) | ee_pos(3) | ee_quat(4) ] float32 LE
    """
    payload = np.concatenate([q_cmd, target_pos, ee_pos]).astype(np.float32)
    sock.sendto(payload.tobytes(), (UNITY_IP, UNITY_PORT))

def send_cmd4(q_cmd: np.ndarray, target_pos: np.ndarray, ee_pos: np.ndarray, target_quat: np.ndarray, ee_quat: np.ndarray):
    """
    패킷: [ q_cmd(n) | tau(n) | ee_pos(3) | ee_quat(4) ] float32 LE
    """
    """
    arrays = [
        q_cmd.ravel(),
        target_pos.ravel(),
        ee_pos.ravel(),
        target_quat.ravel(),   # 2D든 1D든 모두 1D로 펼침
        ee_quat.ravel()
    ]
    """
    #payload = np.concatenate(arrays).astype(np.float32)
    payload = np.concatenate([q_cmd, target_pos, ee_pos, target_quat, ee_quat]).astype(np.float32)
    sock.sendto(payload.tobytes(), (UNITY_IP, UNITY_PORT))