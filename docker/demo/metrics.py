"""Metrics of Table II, computed from the recorded raw observations and actions only.

Raw observation: joints 0-6, joint speeds 7-13, end effector 14.., ..., last value = floor collision.
Reacher (34 values): end-effector position [-19:-16], target position [-13:-10] (Unity axes, y up).
Grasper (43 values): end-effector position 14-16, two axis vectors 17-22, cube position 32-34.
"""
import numpy as np

LIMITS = np.array([2.61799, 1.74533, 2.61799, 1.74533, 2.61799, 1.74533, 2.61799])
CUBE = np.array([0.4, 0.225, 0.4])


def continuity(actions):
    """100 * mean squared change of the action, relative to the largest possible change (2)."""
    return 100 * np.mean((np.diff(actions, axis=0) / 2) ** 2)


def reacher(obs, act):
    """Per-environment metrics of one episode of at most 500 steps."""
    horizon = 500
    obs, act = obs[1:horizon + 1], act[1:horizon + 1]
    rows = []
    for env in range(obs.shape[1]):
        o = obs[:, env]
        dist = np.linalg.norm(o[:, -13:-10] - o[:, -19:-16], axis=1)
        bad = (o[:, -1] > 0) | (np.abs(o[:, :2]) > LIMITS[:2]).any(axis=1)
        end = int(np.argmax(bad)) + 1 if bad.any() else horizon
        reward = -dist[:end].sum()
        if bad.any():
            reward += dist[end - 1] - dist[end - 1] * (horizon - end)
        rows.append((reward, dist[horizon // 2:end].mean() if end > horizon // 2 else dist[end - 1],
                     continuity(act[:end, env]), float(bad.any())))
    return dict(zip(("reward", "distance", "continuity", "failed"), np.array(rows).T))


def grasper(obs, act):
    """Reach phase of 200 steps, then closing and lifting; the last observation decides success."""
    reach = 200
    rows = []
    for env in range(obs.shape[1]):
        o = obs[1:, env]
        fwd = o[:, 20:23]
        up = np.cross(o[:, 17:20], fwd)
        cost = (np.linalg.norm(CUBE - o[:, 14:17], axis=1)
                + 0.5 * np.linalg.norm(up + np.array([0, 1, 0]), axis=1))
        bad = (o[:, -1] > 0) | (np.abs(o[:, :7]) > LIMITS).any(axis=1) | (o[:, 15] <= 0.05)
        # the authors look at collisions only in the steps that they evaluate: 1..200 and the last
        used = np.r_[np.arange(reach), len(o) - 1]
        stopped = np.maximum.accumulate(bad[used])
        lifted = o[used, 33] > 0.3
        rows.append(((-cost[used] - stopped + 10 * lifted).sum(), float(lifted[-1]),
                     continuity(act[1:reach + 1, env]), float(stopped[:reach].any())))
    return dict(zip(("reward", "grasp", "continuity", "failed"), np.array(rows).T))


def episode(path, task):
    """Metrics of the first episode in a recording (the rest is the automatic reset)."""
    data = np.load(path)
    commands = list(data["commands"])
    end = commands.index("RESET", 1) if "RESET" in commands[1:] else len(commands)
    if task == "reacher":
        # single environments may reset earlier; their own episode is cut by the terminal condition
        keep = [0] + [i for i, c in enumerate(commands) if c == "ACTION"]
        return reacher(data["observations"][keep], data["actions"][keep]), data
    return grasper(data["observations"][:end], data["actions"][:end]), data
