"""Evaluate one policy as scripts/evaluate_model.py does, and record what the simulator returned.

The environment, the simulator interface, the model loader and calculate_mean_reward are the
authors'. This file only adds a recorder around the simulator requests.
"""
import argparse
import ast
import json
import os
import subprocess
import sys
import time

sys.path[:0] = ["scripts", "external/stable-baselines3"]

import numpy as np  # noqa: E402
import simulator_vec_env  # noqa: E402
from config import Config  # noqa: E402
from crl.ppo_ewc import PPO_EWC  # noqa: E402
from utils import calculate_mean_reward, get_env  # noqa: E402

TASKS = {"reacher": 2, "grasper": 7}


class Recorder(simulator_vec_env.SimulatorVecEnv):
    """Keeps every request (command, actions) and every raw observation."""

    def __init__(self, *args, **kwargs):
        self.sent_commands, self.sent_actions, self.raw_observations = [], [], []
        super().__init__(*args, **kwargs)

    def _create_request(self, command, environments, actions=None):
        self.sent_commands.append(command)
        self.sent_actions.append(np.full((self.num_envs,) + self.action_space.shape, np.nan)
                                 if actions is None else np.array(actions, dtype=float))
        return super()._create_request(command, environments, actions)

    def _send_request(self, content):
        reply = super()._send_request(content)
        self.raw_observations.append([ast.literal_eval(r)["Observation"] for r in reply])
        return reply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, help="output .npz")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    config = Config.get_config_dict()
    config.update(experiment_type=args.task, number_joints=TASKS[args.task], mode=0, n_envs=50,
                  random_torque=False, random_latency=False, random_noise=False,
                  working_dir=os.path.dirname(os.path.abspath(args.out)))

    if args.headless:
        real_popen = subprocess.Popen

        def popen(command, **kwargs):
            return real_popen(command + ["-batchmode", "-nographics"], **kwargs)

        simulator_vec_env.subprocess.Popen = popen

    import utils
    utils.SimulatorVecEnv = Recorder
    env = get_env(config)
    model = PPO_EWC.load(args.model, device="cpu")
    start = time.time()
    author_reward = calculate_mean_reward(model=model, env=env, render=False, n_runs=1, seed=17)
    seconds = time.time() - start
    recorder = env.venv
    np.savez_compressed(args.out, commands=np.array(recorder.sent_commands),
                        actions=np.array(recorder.sent_actions),
                        observations=np.array(recorder.raw_observations, dtype=float),
                        author_reward=author_reward, seconds=seconds)
    print(json.dumps({"author_reward": float(author_reward), "seconds": round(seconds, 1)}))


if __name__ == "__main__":
    main()
