"""Simulation adapters and the shared policy observation format."""

import json
import os

import numpy as np

IMAGE = "observation.image"
STATE = "observation.state"
ACTION = "action"
IMAGE_SIZE = 96
LIFT_DEFAULT_HORIZON = 400
PUSHT_HORIZON = 300


def read_lift_metadata(demos):
    attrs = demos["data"].attrs
    if "env_args" in attrs:
        metadata = json.loads(attrs["env_args"])
    else:
        kwargs = json.loads(attrs["env_info"])
        name = kwargs.pop("env_name")
        metadata = {
            "env_name": name,
            "env_kwargs": kwargs,
            "env_version": attrs["repository_version"],
        }
    if metadata["env_name"] != "Lift":
        raise ValueError("Expected Lift demonstrations")
    return metadata


class Lift:
    def __init__(self, metadata, camera=True, replay_horizon=None):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import robosuite

        kwargs = dict(metadata["env_kwargs"])
        kwargs.update(
            has_renderer=False,
            has_offscreen_renderer=camera,
            use_camera_obs=False,
            camera_names="agentview",
            camera_heights=IMAGE_SIZE,
            camera_widths=IMAGE_SIZE,
            camera_depths=False,
            reward_shaping=False,
            horizon=replay_horizon or kwargs.get("horizon", LIFT_DEFAULT_HORIZON),
            ignore_done=False,
        )
        self.env = robosuite.make("Lift", **kwargs)
        self.fps = int(self.env.control_freq)
        self.horizon = int(self.env.horizon)
        self.low, self.high = self.env.action_spec
        self.camera = camera
        self.steps = 0

    def observe(self):
        data = self.env._get_observations(force_update=True)
        state = np.concatenate(
            [data["robot0_eef_pos"], data["robot0_eef_quat"], data["robot0_gripper_qpos"]]
        ).astype(np.float32)
        observation = {STATE: state}
        if self.camera:
            image = self.env.sim.render(
                width=IMAGE_SIZE, height=IMAGE_SIZE, camera_name="agentview"
            )
            observation[IMAGE] = np.ascontiguousarray(image[::-1])
        return observation

    def reset(self, seed):
        # robosuite 1.4 samples initialization from NumPy's global RNG.
        rng = np.random.get_state()
        try:
            np.random.seed(seed)
            self.env.reset()
        finally:
            np.random.set_state(rng)
        self.steps = 0
        return self.observe()

    def restore_episode(self, demo):
        self.env.reset()
        model = demo.attrs["model_file"]
        if isinstance(model, bytes):
            model = model.decode()
        self.env.reset_from_xml_string(self.env.edit_model_xml(model))
        self.env.sim.reset()
        self.restore_state(demo["states"][0])
        self.steps = 0

    def restore_state(self, state):
        self.env.sim.set_state_from_flattened(state)
        self.env.sim.forward()

    def advance(self, action):
        _, reward, _, _ = self.env.step(action)
        self.steps += 1
        success = bool(self.env._check_success())
        return float(reward), success, self.steps >= self.horizon and not success, {}

    def step(self, action):
        result = self.advance(action)
        return (self.observe(), *result)

    def close(self):
        self.env.close()


class PushT:
    def __init__(self):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import gymnasium as gym

        self.env = gym.make(
            "gym_pusht:gym_pusht/PushT-v0",
            obs_type="pixels_agent_pos",
            render_mode="rgb_array",
            observation_width=IMAGE_SIZE,
            observation_height=IMAGE_SIZE,
            max_episode_steps=PUSHT_HORIZON,
        )
        self.fps = int(self.env.metadata["render_fps"])
        self.horizon = PUSHT_HORIZON
        self.low = self.env.action_space.low
        self.high = self.env.action_space.high

    @staticmethod
    def observe(data):
        return {
            STATE: np.asarray(data["agent_pos"], dtype=np.float32),
            IMAGE: np.ascontiguousarray(data["pixels"]),
        }

    def reset(self, seed):
        data, _ = self.env.reset(seed=seed)
        return self.observe(data)

    def step(self, action):
        data, reward, terminated, truncated, info = self.env.step(action)
        return self.observe(data), float(reward), bool(terminated), bool(truncated), info

    def close(self):
        self.env.close()


def make_env(task, lift_metadata=None):
    if task == "pusht":
        return PushT()
    if lift_metadata is None:
        raise ValueError("Lift requires --lift-metadata from prepare-lift")
    return Lift(json.loads(lift_metadata.read_text()))
