from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from motions.motion import Motion
from motions.motion import LoopMode
from robots.g1_constants import DOF_SIZE
from scripts.csv_to_npz import convert_csv_to_motion


def main() -> None:
    num_frames = 3
    csv = np.zeros((num_frames, 3 + 4 + DOF_SIZE), dtype=np.float32)
    csv[:, 0] = np.array([0.0, 0.1, 0.2], dtype=np.float32)
    csv[:, 6] = 1.0
    csv[:, 7:] = np.linspace(0.0, 0.2, num_frames * DOF_SIZE, dtype=np.float32).reshape(num_frames, DOF_SIZE)

    motion = convert_csv_to_motion(csv, fps=30.0, loop_mode=LoopMode.CLAMP)
    assert motion.joint_pos.shape == (num_frames, DOF_SIZE)
    assert motion.body_pos_w.shape[0] == num_frames
    assert motion.body_quat_w.shape[0] == num_frames
    assert motion.body_pos_w.shape[2] == 3
    assert motion.body_quat_w.shape[2] == 4
    assert motion.body_names[0] == "pelvis"
    assert "torso_link" in motion.body_names
    assert len(motion.body_names) == motion.body_pos_w.shape[1]

    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "clip.npz"
        motion.save(out)
        loaded = Motion.load(out)
        assert loaded.joint_pos.shape == (num_frames, DOF_SIZE)
        assert loaded.body_pos_w.shape == motion.body_pos_w.shape
        assert loaded.body_names == motion.body_names

    print("csv_to_npz smoke tests passed")


if __name__ == "__main__":
    main()
