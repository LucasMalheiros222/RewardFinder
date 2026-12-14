import json
from pathlib import Path

import torch
import gymnasium as gym
from stable_baselines3 import PPO

def get_data(target_file):
    local_file = Path(__file__).resolve()
    RewardFinder_path = local_file.parent.parent
    master_path = RewardFinder_path / "env_paths" / "Paths.json"

    with open(master_path) as file:
        file_path = RewardFinder_path / json.load(file).get(target_file)

    with open(file_path) as file:
        data = json.load(file)

    return data


NNList = get_data("FeedForwardMLP")
NNSize = NNList[1]

print(NNSize)

policy_kwargs = dict(
    #activation_fn=torch.nn.ReLU,
    net_arch=NNSize
)

model = PPO("MlpPolicy", "CartPole-v1", policy_kwargs=policy_kwargs)
model.learn(10000, progress_bar=True)

test_env = gym.make("CartPole-v1")
obs, info = test_env.reset()
total_reward = 0

active = True

while active:
    action, _state = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    total_reward += reward
    active = not (terminated or truncated)

print(total_reward)

    

