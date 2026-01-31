from typing import Optional, Callable

import gymnasium as gym
import numpy as np
import torch


def training_loop(
    env: gym.Env,
    model,
    action_function: Optional[Callable] = None,
    timesteps=1000,
):
    done = False
    s, info = env.reset()
    data = {"s": [], "a": [], "r": []}

    for i in range(timesteps):
        state = torch.from_numpy(np.expand_dims(s, axis=0))
        policy = model(state).detach().numpy()

        if action_function:
            action = action_function(policy)[0]
        else:
            action = np.argmax(policy, axis=1)[0]

        data["s"].append(s)
        data["a"].append(action)

        s, r, done, truncated, info = env.step(action)
        data["r"].append(r)

        if done:
            break

    env.close()
    model.custom_train(
        np.array(data["s"]), np.array(data["a"]), np.array(data["r"]), 100
    )
