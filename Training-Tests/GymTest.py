import torch
import gymnasium as gym
import stable_baselines3


env = gym.make("CartPole-v1")

observation, info = env.reset()

print("starting observation:", observation)

episode_over = False
total_reward = 0

while not episode_over:
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    episode_over = terminated or truncated

print("episode finished. total reward:", total_reward)
env.close
