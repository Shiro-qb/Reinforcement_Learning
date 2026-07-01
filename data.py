import gymnasium as gym
import numpy as np
import random

from pandas.io.stata import excessive_string_length_error

# 1. Setup environment and Q-table
env = gym.make("FrozenLake-v1", is_slippery=True)  # Turned off slippery mode to make it easier to learn
q_table = np.zeros([env.observation_space.n, env.action_space.n])  # 16x4 table

# 2. Hyperparameters (The settings for our AI)
learning_rate = 0.1
discount_factor = 0.95
exploration_rate = 1.0  # Start by exploring 100% of the time
exploration_decay = 0.0005  # Slowly explore less as time goes on

# 3. The Training Loop
for episode in range(20000):
    state, info = env.reset()
    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Choose action: Explore (Random) vs Exploit (Use Q-Table)
        if random.uniform(0, 1) < exploration_rate:
            action = env.action_space.sample()  # Take a random guess
        else:
            action = np.argmax(q_table[state, :])  # Pick the best known move from our table

        # Take the step in the game
        next_state, reward, terminated, truncated, info = env.step(action)
        #--------------------------------------------------------------

        # IMPLEMENT PUNISHMENT AND UPDATING REWARDS
        if terminated:
            if reward == 1.0:
                reward = 20 # Huge reward for winning
            else:
                reward = -5.0 # Penalty for falling into a hole
        else:
            if truncated:
                reward = -10.0
            else:
                reward = -0.02 # Penalty for wasting time
        # -----------------------------------------------------------------
        # Update the Q-Table using the Bellman Equation
        old_value = q_table[state, action]
        if truncated:
            next_max = 0.0
        elif not truncated and not terminated:
            next_max = np.max(q_table[next_state, :])
        else:
            next_max = 0.0

        # The math formula in action
        q_table[state, action] = old_value + learning_rate * (reward + discount_factor * next_max - old_value)

        state = next_state  # Move to the next square

    # Decay the exploration rate so it relies more on its memory over time
    exploration_rate = max(0.01, exploration_rate - exploration_decay)

print("Training finished! Your Q-Table is ready.")


print("\n🤖 Watch the AI play using its Q-Table!")
# 1. Create a visual environment to watch the master at work
visual_env = gym.make("FrozenLake-v1", render_mode="human", is_slippery=False)
state, info = visual_env.reset()
terminated = False
truncated = False


# 2. Play one game using ONLY the Q-table (No more random guessing!)
while not (terminated or truncated):
    # Always pick the action with the highest value in our Q-table for this state
    action = np.argmax(q_table[state, :])

    # Take the step
    state, reward, terminated, truncated, info = visual_env.step(action)

visual_env.close()