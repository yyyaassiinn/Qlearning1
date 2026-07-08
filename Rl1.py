import gymnasium as gym
import numpy as np

def run(episodes):

    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    learning_rate = 0.01
    discount_factor = 0.99
    epsilon = 1.0
    epsilon_decay = 0.9995
    randomness = np.random.default_rng()

    for episode in range(episodes):
        state, info = env.reset()
        terminated = False
        truncated = False

        while not terminated and not truncated:
            if randomness.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_state, reward, terminated, truncated, info = env.step(action)

            q_table[state, action] += learning_rate * (reward + discount_factor * np.max(q_table[next_state]) - q_table[state, action])
            state = next_state

        epsilon *= epsilon_decay
    env.close()
    return q_table
trained_q_table = run(1000000)
print(trained_q_table)