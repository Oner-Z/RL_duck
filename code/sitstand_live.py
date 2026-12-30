"""Single-duck playback with native MuJoCo position actuators and a 50 Hz actor."""

import time
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
from bam.model import load_model
from official_sitstand import OfficialSitStand


class LiveDuck:
    def __init__(self, path):
        self.actor = OfficialSitStand(path)
        root = Path(find_spec("mjlab_microduck").origin).parent
        self.model = m = mujoco.MjModel.from_xml_path(str(root / "robot/microduck/scene.xml"))
        m.opt.timestep = 0.005
        limit = 1.75 * load_model(motor_name="xl330", model="m6").kt.value
        m.actuator_forcerange[:] = [-limit, limit]
        m.actuator_forcelimited[:] = 1
        self.data = mujoco.MjData(m)
        self.trunk = m.body("trunk_base").id
        joints = m.actuator_trnid[:, 0]
        self.qpos = m.jnt_qposadr[joints]
        self.qvel = m.jnt_dofadr[joints]
        self.home = m.key("STAND").qpos[self.qpos].copy()
        self.obs = np.zeros((1, 61), np.float32)
        self.reset()

    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("STAND").id)
        d.qpos[2] = 0.125
        d.ctrl[:] = self.home
        self.obs.fill(0)
        self.substep = 0
        mujoco.mj_forward(m, d)

    def control(self):
        d = self.data
        obs = self.obs[0]
        obs[:3] = d.sensor("imu_ang_vel").data
        obs[3:6] = -d.xmat[self.trunk, 6:9]
        obs[6:20] = d.qpos[self.qpos] - self.home
        obs[20:34] = d.qvel[self.qvel]
        obs[48] = 400 <= self.substep % 2400 < 1300
        (action,) = self.actor.session.run(["actions"], {"obs": self.obs})
        obs[34:48] = action[0]
        d.ctrl[:] = self.home + action[0]

    def step(self):
        if self.substep % 4 == 0:
            self.control()
        mujoco.mj_step(self.model, self.data)
        self.substep += 1


def play(path, *, max_frames=None):
    from queue import SimpleQueue

    import mujoco.viewer

    duck = LiveDuck(path)
    keys = SimpleQueue()
    paused = False
    speed = 1.0
    print("原生 MuJoCo 坐站演示，空格暂停，R 重置，- / = 调速。")
    with mujoco.viewer.launch_passive(
        duck.model, duck.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = duck.trunk
            viewer.cam.distance = 0.55
            viewer.cam.azimuth = 126
            viewer.cam.elevation = -14
        dt = duck.model.opt.timestep
        start = last = stats_start = time.perf_counter()
        deadline = start
        budget = 0.0
        frames = steps = last_frames = 0
        while viewer.is_running():
            now = time.perf_counter()
            # Time the physics independently of display refresh. Bound catch-up after a stall.
            if not paused:
                budget += min(now - last, 0.1) * speed
            last = now
            while not keys.empty():
                key = keys.get()
                if key == ord(" "):
                    paused = not paused
                elif key == ord("R"):
                    duck.reset()
                    budget = 0.0
                elif key == ord("-"):
                    speed = max(0.25, speed / 2)
                elif key == ord("="):
                    speed = min(4.0, speed * 2)
            while budget >= dt:
                duck.step()
                steps += 1
                budget -= dt
            viewer.sync(state_only=True)
            frames += 1
            if max_frames and frames >= max_frames:
                break
            if now - stats_start >= 1 and viewer.is_running():
                elapsed = now - stats_start
                viewer.set_texts(
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_150.value,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                        "Target RT\nActual RT\nSync Hz",
                        f"{speed:.2f}x\n{steps * dt / elapsed:.2f}x\n{(frames - last_frames) / elapsed:.0f}",
                    )
                )
                stats_start, steps, last_frames = now, 0, frames
            deadline += 1 / 60
            delay = deadline - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -1 / 60:
                deadline = time.perf_counter()
        if max_frames:
            print("frames", frames, "wall", time.perf_counter() - start, "sim", duck.data.time)
