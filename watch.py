import time
import torch
import numpy as np
import rlviser_py as rlviser
from rlgym.api import RLGym, Renderer
from rlgym.rocket_league.sim import RocketSimEngine
# Import your specific environment setup functions
# (Ensure your training script imports are accessible or copy build_rlgym_v2_env here)


class SpeedTowardBallReward(RewardFunction[AgentID, GameState, float]):
    """Rewards the agent for moving quickly toward the ball"""
    
    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass
    
    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            car_physics = car.physics if car.is_orange else car.inverted_physics
            ball_physics = state.ball if car.is_orange else state.inverted_ball
            player_vel = car_physics.linear_velocity
            pos_diff = (ball_physics.position - car_physics.position)
            dist_to_ball = np.linalg.norm(pos_diff)
            dir_to_ball = pos_diff / dist_to_ball

            speed_toward_ball = np.dot(player_vel, dir_to_ball)

            rewards[agent] = max(speed_toward_ball / common_values.CAR_MAX_SPEED, 0.0)
        return rewards

class InAirReward(RewardFunction[AgentID, GameState, float]):
    """Rewards the agent for being in the air"""
    
    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass
    
    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        return {agent: float(not state.cars[agent].on_ground) for agent in agents}

class VelocityBallToGoalReward(RewardFunction[AgentID, GameState, float]):
    """Rewards the agent for hitting the ball toward the opponent's goal"""
    
    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass
    
    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            ball = state.ball
            if car.is_orange:
                goal_y = -common_values.BACK_NET_Y
            else:
                goal_y = common_values.BACK_NET_Y

            ball_vel = ball.linear_velocity
            pos_diff = np.array([0, goal_y, 0]) - ball.position
            dist = np.linalg.norm(pos_diff)
            dir_to_goal = pos_diff / dist
            
            vel_toward_goal = np.dot(ball_vel, dir_to_goal)
            rewards[agent] = max(vel_toward_goal / common_values.BALL_MAX_SPEED, 0)
        return rewards
    

def build_rlgym_v2_env():
    import numpy as np
    from rlgym.api import RLGym
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.done_conditions import GoalCondition, NoTouchTimeoutCondition, TimeoutCondition, AnyCondition
    from rlgym.rocket_league.obs_builders import DefaultObs
    from rlgym.rocket_league.reward_functions import CombinedReward, GoalReward
    from rlgym.rocket_league.sim import RocketSimEngine
    from rlgym.rocket_league.state_mutators import MutatorSequence, FixedTeamSizeMutator, KickoffMutator
    from rlgym.rocket_league import common_values
    from rlgym_ppo.util import RLGymV2GymWrapper

    spawn_opponents = True
    team_size = 1
    blue_team_size = team_size
    orange_team_size = team_size if spawn_opponents else 0
    action_repeat = 8
    no_touch_timeout_seconds = 30
    game_timeout_seconds = 300

    action_parser = RepeatAction(LookupTableAction(), repeats=action_repeat)
    termination_condition = GoalCondition()
    truncation_condition = AnyCondition(
        NoTouchTimeoutCondition(timeout_seconds=no_touch_timeout_seconds),
        TimeoutCondition(timeout_seconds=game_timeout_seconds)
    )

    reward_fn = CombinedReward(
        (InAirReward(), 0.002),
        (SpeedTowardBallReward(), 0.01),
        (VelocityBallToGoalReward(), 0.1),
        (GoalReward(), 10.0)
    )

    obs_builder = DefaultObs(zero_padding=None,
                           pos_coef=np.asarray([1 / common_values.SIDE_WALL_X, 
                                              1 / common_values.BACK_NET_Y, 
                                              1 / common_values.CEILING_Z]),
                           ang_coef=1 / np.pi,
                           lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
                           ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
                           boost_coef=1 / 100.0)

    state_mutator = MutatorSequence(
        FixedTeamSizeMutator(blue_size=blue_team_size, orange_size=orange_team_size),
        KickoffMutator()
    )

    rlgym_env = RLGym(
        state_mutator=state_mutator,
        obs_builder=obs_builder,
        action_parser=action_parser,
        reward_fn=reward_fn,
        termination_cond=termination_condition,
        truncation_cond=truncation_condition,
        transition_engine=RocketSimEngine()
    )

    return RLGymV2GymWrapper(rlgym_env)

# --- CONFIGURATION ---
# Path to the specific checkpoint folder (e.g., "data/checkpoints/12345678/1000000_steps")
CHECKPOINT_PATH = "data/checkpoints/LOAD_YOUR_PATH_HERE" 
# ---------------------

class RLViserRenderer(Renderer):
    def __init__(self):
        super().__init__()
        
    def render(self, state, shared_info) -> None:
        rlviser.render(state) # Render the current state using rlviser

def build_vis_env():
    """Rebuilds the env but adds the Renderer."""
    # We grab the base env from your original function
    # Note: We need to access the internal RLGym object, not the Gym wrapper
    # So we rebuild it manually here with the renderer attached.
    
    # ... COPY PASTE THE BODY OF 'build_rlgym_v2_env' HERE ...
    # BUT change the RLGym(...) call to include the renderer:
    
    # Example (Condensed):
    # ... (Your ObsBuilder, RewardFn, etc from previous script) ...
    
    rlgym_env = RLGym(
        state_mutator=state_mutator,
        obs_builder=obs_builder,
        action_parser=action_parser,
        reward_fn=reward_fn,
        termination_cond=termination_condition,
        truncation_cond=truncation_condition,
        transition_engine=RocketSimEngine(),
        renderer=RLViserRenderer() # <--- THIS IS THE KEY CHANGE
    )
    return rlgym_env

def run_visualizer():
    # 1. Load the Environment
    env = build_vis_env()
    
    # 2. Load the Policy (The Brain)
    # RLGym-PPO saves the policy as 'policy.pt'
    policy_path = f"{CHECKPOINT_PATH}/policy.pt"
    print(f"Loading policy from: {policy_path}")
    
    # We need to recreate the policy network structure. 
    # The easiest way is to let the Learner do it, or load it manually if you know the shape.
    # Here we will use the Learner to load it safely without starting training.
    from rlgym_ppo import Learner
    
    # Initialize a dummy learner just to load weights (n_proc=1 to save resources)
    learner = Learner(build_rlgym_v2_env, n_proc=1, 
                      policy_layer_sizes=[2048, 2048, 1024, 1024], # MUST MATCH TRAINING
                      critic_layer_sizes=[2048, 2048, 1024, 1024], # MUST MATCH TRAINING
                      device="cuda") # Or cpu
    
    learner.load(CHECKPOINT_PATH)
    agent = learner.agent
    print("Policy loaded!")

    # 3. Run the Loop
    obs = env.reset()
    done = False
    
    print("Press Play in RLViser window...")
    
    while True:
        # Get action from the bot
        # RLGym-PPO agent expects a batch, so we wrap obs in a list
        actions, _, _ = agent.get_action([obs]) 
        action = actions[0] # Unwrap

        # Step the environment
        obs = env.step(action)
        
        # Render
        env.render()
        
        # Slow down to make it watchable (Rocket League runs at 120 ticks/sec usually)
        time.sleep(1/120)

if __name__ == "__main__":
    run_visualizer()