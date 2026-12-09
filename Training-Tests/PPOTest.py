import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


vec_env = make_vec_env("CartPole-v1", 10, seed=1)

model = PPO("MlpPolicy", vec_env, seed=1, verbose=0)
model.learn(1000, progress_bar=True)

test_env = gym.make("CartPole-v1")

observation, info = test_env.reset(seed=1)
total_reward = 0

active = True

while active:
    action, _state = model.predict(observation, deterministic=True)
    observation, rewards, terminated, truncated, info = test_env.step(action)
    active = not (terminated or truncated)

    total_reward += rewards

print(total_reward)
