import torch.nn.functional as F
import numpy as np

from sai_rl import SAIClient

from policy_gradient import PolicyGradientFF
from training import training_loop

## Initialize the SAI client
sai = SAIClient(comp_id="squid-hunt-ualberta")

## Make the environment
env = sai.make_env()

## Create the model
model = PolicyGradientFF(
    n_features=env.observation_space.shape[0],  # type: ignore
    n_actions=env.action_space.n,  # type: ignore
    neurons=[24, 12, 6],
    activation_function=F.relu,
    learning_rate=0.0001,
)


## Define an action function
def action_function(policy):
    return np.argmax(policy, axis=1)


## Train the model
training_loop(env, model, action_function)

## Watch
sai.watch(model, action_function)

## Benchmark the model locally
sai.benchmark(model, action_function)

## Save and submit the model
sai.submit("My First Model", model, action_function)
