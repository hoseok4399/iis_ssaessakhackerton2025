# xacro_utils.py
"""
xacro → urdf 변환 (ROS 없어도 사용 가능).
Python 3.12 minidom 이슈를 한 줄 monkey‑patch 로 우회.
"""
import pathlib, tempfile, xacro, xml.dom.minidom as minidom

# ── Py‑3.12 버그 패치 ─────────────────────────────────────
def _write_data(writer, text, *unused):
    writer.write(text)
minidom._write_data = _write_data      # 덮어쓰기

# ── 변환 함수 ────────────────────────────────────────────
def xacro_to_urdf(xacro_path: str) -> str:
    p = pathlib.Path(xacro_path)
    if p.suffix == ".urdf":
        return str(p)

    doc = xacro.process_file(str(p))       # DOM
    urdf_xml = doc.toxml()                 # str

    out = pathlib.Path(tempfile.gettempdir()) / (p.stem + "_tmp.urdf")
    out.write_text(urdf_xml, encoding="utf-8")
    return str(out)