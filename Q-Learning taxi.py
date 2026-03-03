# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported:
# pip install numpy==1.21.0

import random
import gym

# Creating a Taxi-v3 environment in text rendering mode (ansi)
env = gym.make("Taxi-v3", render_mode = "ansi")

# Initialize the environment (reset is required before render)
state, _ = env.reset()
print(env.render())                                                                 # Display the current state of the environment in text form

# Q-learning training parameters
alpha = 0.4                                                                         # Learning rate
gamma = 0.999                                                                       # Discount factor (future reward)
epsilon = 0.017                                                                     # Probability of random action choice (ε-greedy strategy)

# Create a Q-table and fill it with zeros
q = {}
for s in range(env.observation_space.n):                                            # Through all possible states
    for a in range(env.action_space.n):                                             # Through all possible actions
        q[(s, a)] = 0.0                                                             # Initial value Q(s, a) = 0

# Q-table update function using Q-learning formula
def update_q_table(prev_state, action, reward, nextstate, alpha, gamma):
    # Select the best estimate Q for the next state
    qa = max([q[(nextstate, a)] for a in range(env.action_space.n)])
    # Update the Q value for the current state and action
    q[(prev_state, action)] += alpha * (reward + gamma * qa - q[(prev_state, action)])

# Action selection function for the ε-greedy strategy
def epsilon_greedy_policy(state, epsilon):
    if random.uniform(0, 1) < epsilon:                                              # Random action with probability ε
        return env.action_space.sample()
    else:                                                                           # Otherwise, we choose the action with the maximum value of Q(s, a)
        return max(range(env.action_space.n), key = lambda x: q[(state, x)])

# Launching training on 8000 episodes
for i in range(8000):
    print(f"Steps during training: {i + 1}")
    r = 0                                                                           # Total Episode Reward
    prev_state, _ = env.reset()                                                     # Initial state
    while True:
        action = epsilon_greedy_policy(prev_state, epsilon)                         # Select an action
        nextstate, reward, done, _, _ = env.step(action)                            # Taking a step into the environment
        # Record the actions taken by the agent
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
        update_q_table(prev_state, action, reward, nextstate, alpha, gamma)         # Updating the Q-table
        prev_state = nextstate                                                      # Transition to the next state
        r += reward                                                                 # Sum up the reward
        if done:                                                                    # If the episode is completed, we exit the loop
            break
    print("Total reward:", r)                                                       # Display the total reward for the episode

env.close()                                                                         # Close the environment after training