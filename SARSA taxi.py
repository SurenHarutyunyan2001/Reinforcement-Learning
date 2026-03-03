# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported:
# pip install numpy==1.21.0

import gym
import random
import numpy as np

env = gym.make('Taxi-v3')

alpha = 0.85                                                # Learning speed
gamma = 0.90                                                # Discount factor
epsilon = 0.8                                               # Probability of a random action

# Initializing the Q-table
Q = {}
for s in range(env.observation_space.n):
    for a in range(env.action_space.n):
        Q[(s, a)] = 0.0

# Action selection function for the ε-greedy strategy
def epsilon_greedy(state, epsilon):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    else:
        return max(range(env.action_space.n), key = lambda x: Q[(state, x)])

# Training the SARSA algorithm
for i in range(4000):
    print(f"Steps during training: {i + 1}")
    r = 0
    state, _ = env.reset()                                  # reset() returns a tuple (state, info)
    action = epsilon_greedy(state, epsilon)                 # Select the first action
    
    while True:
        nextstate, reward, terminated, truncated, _ = env.step(action)   
        done = bool(terminated or truncated)                # Convert to standard bool type
        nextaction = epsilon_greedy(nextstate, epsilon)     # Select the next action
        
        # Record the actions performed by the agent BEFORE updating the Q-table
        if action == 0:
            print('Up')
        elif action == 1:
            print('Right')
        elif action == 2:
            print('Down')
        elif action == 3:
            print('Left')
        elif action == 4:
            print('Take a passenger')
        elif action == 5:
            print('Expectation')
        
        # Updating the Q-table using the SARSA algorithm
        Q[(state, action)] += alpha * (reward + gamma * Q[(nextstate, nextaction)] - Q[(state, action)])
        
        action = nextaction
        state = nextstate
        r += reward
        if done:
            break
    print("Total reward:", r)                               # Display the total reward for the episode
env.close()