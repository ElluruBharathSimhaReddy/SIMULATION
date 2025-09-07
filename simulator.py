

import numpy as np
import random
import matplotlib.pyplot as plt
import time
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches

class CityEnvironment:
    def __init__(self, grid_size=10):
        self.grid_size = grid_size
        self.obstacles = []  # Buildings, trees, etc.
        self.customers = []  # Delivery locations
        self.charging_stations = []  # Battery recharge points
        self.drone_position = [0, 0]  # Start at warehouse
        self.warehouse = [0, 0]
        self.battery_level = 100
        self.max_battery = 100
        self.battery_drain_rate = 2  # Per move
        self.package_delivered = False
        self.current_package_dest = None
        self.steps = 0
        self.max_steps = 100
        self.total_deliveries = 0
        
        # Initialize environment
        self._generate_environment()
        
    def _generate_environment(self):
        # Add some obstacles (buildings)
        for _ in range(5):
            x, y = random.randint(2, self.grid_size-2), random.randint(2, self.grid_size-2)
            if [x, y] != self.warehouse:
                self.obstacles.append([x, y])
        
        # Add customers (delivery points)
        for _ in range(3):
            x, y = random.randint(1, self.grid_size-1), random.randint(1, self.grid_size-1)
            if [x, y] != self.warehouse and [x, y] not in self.obstacles:
                self.customers.append([x, y])
        
        # Add charging stations
        for _ in range(2):
            x, y = random.randint(1, self.grid_size-1), random.randint(1, self.grid_size-1)
            if [x, y] != self.warehouse and [x, y] not in self.obstacles:
                self.charging_stations.append([x, y])
        
        # Assign first package
        self._assign_new_package()
    
    def _assign_new_package(self):
        if self.customers:
            self.current_package_dest = random.choice(self.customers)
            self.package_delivered = False
    
    def reset(self):
        self.drone_position = self.warehouse.copy()
        self.battery_level = self.max_battery
        self.package_delivered = False
        self.steps = 0
        self._assign_new_package()
        return self._get_state()
    
    def _get_state(self):
        # State representation: [x, y, battery_level, has_package, dest_x, dest_y]
        has_package = 1 if not self.package_delivered else 0
        dest_x, dest_y = self.current_package_dest if self.current_package_dest else [0, 0]
        return [self.drone_position[0], self.drone_position[1], 
                self.battery_level, has_package, dest_x, dest_y]
    
    def step(self, action):
        """Actions: 0=up, 1=right, 2=down, 3=left, 4=stay (hover)"""
        self.steps += 1
        reward = -1  # Small penalty for each step
        done = False
        
        # Move drone based on action
        new_position = self.drone_position.copy()
        
        if action == 0 and new_position[1] < self.grid_size - 1:  # Up
            new_position[1] += 1
        elif action == 1 and new_position[0] < self.grid_size - 1:  # Right
            new_position[0] += 1
        elif action == 2 and new_position[1] > 0:  # Down
            new_position[1] -= 1
        elif action == 3 and new_position[0] > 0:  # Left
            new_position[0] -= 1
        # Action 4: Stay in place (hover)
        
        # Check if new position is valid (not obstacle)
        if new_position not in self.obstacles:
            self.drone_position = new_position
            self.battery_level -= self.battery_drain_rate
        else:
            reward = -5  # Penalty for trying to go through obstacle
        
        # Check if at charging station
        if self.drone_position in self.charging_stations:
            self.battery_level = min(self.max_battery, self.battery_level + 20)
            reward += 2  # Small reward for charging
        
        # Check if package delivered
        if not self.package_delivered and self.drone_position == self.current_package_dest:
            reward = 50  # Big reward for delivery
            self.package_delivered = True
            self.total_deliveries += 1
            # Return to warehouse for new package
            self.current_package_dest = self.warehouse
        
        # Check if returned to warehouse with empty package slot
        elif self.package_delivered and self.drone_position == self.warehouse:
            reward = 30  # Reward for returning
            self._assign_new_package()
        
        # Check if battery dead
        if self.battery_level <= 0:
            reward = -20
            done = True
        
        # Check if max steps reached
        if self.steps >= self.max_steps:
            done = True
        
        return self._get_state(), reward, done

class DroneAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.exploration_rate = 0.3
        self.exploration_decay = 0.995
        self.min_exploration = 0.01
        
        # Q-table: state -> action values
        self.q_table = {}
    
    def get_state_key(self, state):
        # Convert state to tuple for dictionary key
        return tuple(state)
    
    def choose_action(self, state):
        state_key = self.get_state_key(state)
        
        # Initialize Q-values if state not seen before
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        
        # Exploration vs exploitation
        if random.random() < self.exploration_rate:
            return random.randint(0, self.action_size - 1)
        else:
            return np.argmax(self.q_table[state_key])
    
    def learn(self, state, action, reward, next_state, done):
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        
        # Initialize Q-values if states not seen before
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.action_size)
        
        # Q-learning update
        old_value = self.q_table[state_key][action]
        next_max = np.max(self.q_table[next_state_key])
        
        # Calculate new Q-value
        if done:
            target = reward
        else:
            target = reward + self.discount_factor * next_max
        
        self.q_table[state_key][action] = old_value + self.learning_rate * (target - old_value)
        
        # Decay exploration rate
        self.exploration_rate = max(self.min_exploration, 
                                   self.exploration_rate * self.exploration_decay)

class DroneSimulator:
    def __init__(self):
        self.env = CityEnvironment(grid_size=10)
        self.agent = DroneAgent(state_size=6, action_size=5)
        self.episodes = 500
        self.rewards_history = []
        self.deliveries_history = []
    
    def train(self):
        print("Training drone agent...")
        
        for episode in range(self.episodes):
            state = self.env.reset()
            total_reward = 0
            done = False
            
            while not done:
                action = self.agent.choose_action(state)
                next_state, reward, done = self.env.step(action)
                
                self.agent.learn(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
            
            self.rewards_history.append(total_reward)
            self.deliveries_history.append(self.env.total_deliveries)
            
            if episode % 50 == 0:
                print(f"Episode {episode}, Total Reward: {total_reward}, "
                      f"Deliveries: {self.env.total_deliveries}, "
                      f"Exploration: {self.agent.exploration_rate:.3f}")
    
    def simulate(self, episodes=3):
        print("\nRunning simulation...")
        
        for episode in range(episodes):
            state = self.env.reset()
            done = False
            steps = []
            
            print(f"\nSimulation Episode {episode + 1}:")
            print(f"Start: Warehouse at {self.env.warehouse}")
            print(f"Delivery to: {self.env.current_package_dest}")
            
            while not done:
                # Use learned policy (no exploration)
                state_key = self.agent.get_state_key(state)
                if state_key in self.agent.q_table:
                    action = np.argmax(self.agent.q_table[state_key])
                else:
                    action = random.randint(0, self.agent.action_size - 1)
                
                next_state, reward, done = self.env.step(action)
                steps.append({
                    'position': self.env.drone_position.copy(),
                    'battery': self.env.battery_level,
                    'action': action,
                    'reward': reward
                })
                
                state = next_state
            
            # Print simulation results
            print(f"Completed in {len(steps)} steps")
            print(f"Final battery: {self.env.battery_level}%")
            print(f"Total deliveries: {self.env.total_deliveries}")
            
            # Visualize this episode
            self.visualize_episode(steps, episode)
    
    def visualize_episode(self, steps, episode_num):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot environment and path
        ax1.set_title(f'Drone Delivery Path - Episode {episode_num + 1}')
        ax1.set_xlim(0, self.env.grid_size)
        ax1.set_ylim(0, self.env.grid_size)
        ax1.grid(True)
        
        # Plot obstacles
        for obs in self.env.obstacles:
            ax1.add_patch(patches.Rectangle((obs[0]-0.5, obs[1]-0.5), 1, 1, 
                                          color='red', alpha=0.7))
        
            # Plot charging stations
            for station in self.env.charging_stations:
                ax1.add_patch(patches.Circle((station[0], station[1]), 0.3, 
                                           color='green', alpha=0.7))
        
        # Plot customers
        for customer in self.env.customers:
            ax1.add_patch(patches.Circle((customer[0], customer[1]), 0.3, 
                                       color='blue', alpha=0.7))
        
        # Plot warehouse
        ax1.add_patch(patches.Rectangle((self.env.warehouse[0]-0.5, self.env.warehouse[1]-0.5), 
                                      1, 1, color='orange', alpha=0.7))
        
        # Plot drone path
        positions = [step['position'] for step in steps]
        x, y = zip(*positions)
        ax1.plot(x, y, 'b-', alpha=0.3)
        ax1.plot(x, y, 'bo', markersize=3)
        ax1.plot(x[0], y[0], 'go', markersize=8, label='Start')
        ax1.plot(x[-1], y[-1], 'ro', markersize=8, label='End')
        
        ax1.legend()
        ax1.set_aspect('equal')
        
        # Plot battery level over time
        battery_levels = [step['battery'] for step in steps]
        ax2.plot(battery_levels, 'g-')
        ax2.set_title('Battery Level Over Time')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Battery Level (%)')
        ax2.grid(True)
        ax2.set_ylim(0, self.env.max_battery + 10)
        
        plt.tight_layout()
        plt.savefig(f'drone_simulation_episode_{episode_num + 1}.png')
        plt.close()
    
    def plot_training_progress(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot rewards
        ax1.plot(self.rewards_history)
        ax1.set_title('Total Reward per Episode')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.grid(True)
        
        # Plot deliveries (smoothed)
        window_size = 10
        deliveries_smooth = np.convolve(self.deliveries_history, 
                                      np.ones(window_size)/window_size, 
                                      mode='valid')
        ax2.plot(deliveries_smooth)
        ax2.set_title('Deliveries per Episode (Smoothed)')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Deliveries')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_progress.png')
        plt.show()

# Run the complete simulation
if __name__ == "__main__":
    simulator = DroneSimulator()
    
    # Train the drone agent
    simulator.train()
    
    # Plot training progress
    simulator.plot_training_progress()
    
    # Run visual simulations
    simulator.simulate(episodes=3)
    
    print("Simulation completed! Check the generated PNG files for results.")