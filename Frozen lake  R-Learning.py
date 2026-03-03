import gym
import numpy as np

# Creating a FrozenLake Environment
env = gym.make('FrozenLake-v1')

def value_iteration(env, gamma = 1.0):
    # Initialize the table of values ​​with zeros
    value_table = np.zeros(env.observation_space.n)
    no_of_iterations = 100000                               # Maximum number of iterations
    threshold = 1e-20                                       # Convergence threshold
    
    for i in range(no_of_iterations):
        updated_value_table = np.copy(value_table)          # Copy the current table of values
        
        for state in range(env.observation_space.n):
            Q_value = []                                    # List of Q values for each action
            
            for action in range(env.action_space.n):
                next_states_rewards = []                    # Store possible rewards for the next state
                
                for next_sr in env.P[state][action]:        # Through all possible transitions
                    trans_prob, next_state, reward_prob, _ = next_sr
                    # Calculating the expected value of a state
                    next_states_rewards.append(trans_prob * (reward_prob + gamma * updated_value_table[next_state]))
                
                Q_value.append(np.sum(next_states_rewards))  # Add the reward amount to the Q-value
            
            value_table[state] = max(Q_value)                # Update the state value with the maximum Q-value
        
        # Checking convergence
        if np.sum(np.fabs(updated_value_table - value_table)) <= threshold:
            print('Value-iteration converged on iteration # %d.' % (i + 1))
            break
    
    return value_table

def extract_policy(value_table, gamma = 1.0):
    policy = np.zeros(env.observation_space.n)               # Initializing the policy
    
    for state in range(env.observation_space.n):
        Q_table = np.zeros(env.action_space.n)               # Store Q-values for each action
        
        for action in range(env.action_space.n):
            for next_sr in env.P[state][action]:
                trans_prob, next_state, reward_prob, _ = next_sr
                # Calculate the Q-value for an action
                Q_table[action] += trans_prob * (reward_prob + gamma * value_table[next_state])
        
        policy[state] = np.argmax(Q_table)                   # Select the action with the maximum Q-value
    
    return policy

# Run the value iteration algorithm
optimal_value_function = value_iteration(env = env, gamma = 1.0)
# Extracting the optimal policy
optimal_policy = extract_policy(optimal_value_function, gamma = 1.0)
# Derive the optimal strategy
print(optimal_policy)