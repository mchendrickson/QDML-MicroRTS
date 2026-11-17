import numpy as np
import torch

from evotorch.neuroevolution import NEProblem
from game import Game, GameConfig
from gym_microrts import microrts_ai
from diversity.evaluator import DiversityEvaluator
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from recorder.trajectory import Trajectory


class ConvLSTMProblem(NEProblem):
    def __init__(
        self,
        map_path="maps/8x8/basesWorkers8x8Obstacle.xml",
        max_steps=200,
        opponent=microrts_ai.lightRushAI,
        opponents=None,
        device=None,
        evaluator: DiversityEvaluator = None,
        num_actors=0,
    ):
        self.map_path = map_path
        self.max_steps = max_steps
        self.opponents = tuple(opponents) if opponents is not None else (opponent,)
        if not self.opponents:
            raise ValueError("at least one opponent is required")
        self.policy_device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.evaluator = evaluator
        if self.evaluator is None:
            metrics = GameConfig(
                render=False,
                verbose=False,
                max_steps=max_steps,
            ).metrics
            self.evaluator = DiversityEvaluator(metrics, num_games=1)
            print(self.evaluator.metrics)

        super().__init__(
            objective_sense="max",
            network=ConvLSTMPolicy,
            network_args={
                "input_dim": 29,
                "hidden_dim": 16,
            },
            network_eval_func=self.evaluate_network,
            initial_bounds=(-0.1, 0.1),
            eval_data_length=max(0, len(self.evaluator.metrics)),
            num_actors=num_actors,
            device=self.policy_device,
        )

    @staticmethod
    def aggregate_scores(scores):
        """Average metric scores across opponents while preserving metric order."""
        values = np.asarray(scores, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError("scores must have shape (opponents, metrics)")
        return values.mean(axis=0)

    def evaluate_network(self, network):
        scores = []
        for opponent in self.opponents:
            agent = ConvLSTMAgent(policy=network, device=self.policy_device)
            game = Game(
                agent,
                opponent,
                self.map_path,
                GameConfig(
                    render=False,
                    verbose=False,
                    max_steps=self.max_steps,
                ),
            )
            # Record the game and calculate fitness.
            trajectories = self.evaluator.record_game(game)
            
            # Determine which player the agent controls.
            agent_player_num = 0 if game.p0 is agent else 1
            
            # Calculate diversity metrics using the existing trajectories.
            diversity_scores = np.array([
                metric.score_games([trajectories[agent_player_num]])
                for metric in self.evaluator.metrics
            ], dtype=np.float32)
            fitness = self.fitness_name_tbd(game, agent, trajectories)
            scores.append(np.append(diversity_scores, fitness))

        score = self.aggregate_scores(scores)
        fitness = score[-1]
        behavior_descriptor = score[:-1]
        
        eval_result = torch.tensor(
            [fitness, *behavior_descriptor],
            dtype=torch.float32,
        )
        return eval_result
    
    def fitness_name_tbd(self, game: Game, agent: ConvLSTMAgent, trajectories: list[Trajectory]) -> float:
        # Score will be equal to the sum of reward gained each step of the game. If the result is a
        # draw (e.g. due to reaching
        # the step count), the agent's reward for that game is replaced with a negative number. If
        # the agent lost the game, their reward from that game is halved. The reward gained each
        # step is equal to the following:
        # For every unit (including stationary units like buildings) that the agent has on the map,
        # they gain it's resource cost as reward, divided by its health. For every resource they
        # have that they have not spent, they gain half it's value. Their score is then reduced by
        # the same metric of the enemy. Note that if they lose a unit, they will lose the reward
        # they gained from it in previous steps, divided by the current step number, the same logic
        # applies to damaged units, they only lose reward proportional to how late in the game it
        # is. The same applies to spending saved resources. The amount of reward subtracted due to
        # the enemies units and resources is not divided by the step number, to encourage the agent
        # to destroy the enemy's units and resources as quickly as possible.

        # Determine which player the agent controls.
        if game.p0 is agent:
            agent_player_num = 0
        elif game.p1 is agent:
            agent_player_num = 1
        else:
            raise ValueError("Agent is not one of the players in this game.")

        # Find each player's trajectory using its player number.
        trajectories_by_player = {
            trajectory.player: trajectory
            for trajectory in trajectories
        }

        agent_trajectory = trajectories_by_player[agent_player_num]
        opponent_player_num = 1 - agent_player_num
        opponent_trajectory = trajectories_by_player[opponent_player_num]

        # Convert observations to tensors.
        # Shape: (steps, height, width, 27)
        obs = torch.as_tensor(agent_trajectory.obs, dtype=torch.float32)

        # Convert resource histories to tensors.
        # Each should contain the unspent resources at each recorded step.
        agent_resources = torch.as_tensor(
            agent_trajectory.resources,
            dtype=torch.float32
        ).reshape(-1)

        opponent_resources = torch.as_tensor(
            opponent_trajectory.resources,
            dtype=torch.float32
        ).reshape(-1)

        num_steps = obs.shape[0]

        if len(agent_resources) != num_steps or len(opponent_resources) != num_steps:
            raise ValueError(
                "Observation and resource histories must have the same number of steps."
            )

        # Determine the ownership planes.
        agent_owner_plane = 11 + agent_player_num
        opponent_owner_plane = 11 + opponent_player_num

        agent_mask = obs[..., agent_owner_plane] == 1
        opponent_mask = obs[..., opponent_owner_plane] == 1

        # Get HP category for each cell.
        # Categories: 0 HP, 1 HP, 2 HP, 3 HP, 4+ HP.
        hp_categories = obs[..., 0:5].argmax(dim=-1)

        # Convert HP categories into approximate HP values.
        # For units with max HP <= 4, these values are exact.
        # For units with max HP > 4 (e.g. bases), category 4 is ambiguous.
        # We assume those units are at full HP when in category 4.
        agent_values = torch.zeros(num_steps, dtype=torch.float32)
        opponent_values = torch.zeros(num_steps, dtype=torch.float32)

        for unit_type in agent.unit_infos.values():
            plane = unit_type["plane"]
            cost = unit_type["cost"]
            max_hp = unit_type["max_hp"]

            # Identify cells containing this unit type.
            unit_type_mask = obs[..., plane] == 1

            agent_unit_mask = agent_mask & unit_type_mask
            opponent_unit_mask = opponent_mask & unit_type_mask

            # Estimate current HP.
            # Category 4 means 4 or more HP.
            estimated_hp = hp_categories.float()

            if max_hp > 4:
                estimated_hp = torch.where(
                    hp_categories == 4,
                    torch.tensor(float(max_hp)),
                    estimated_hp
                )

            # Calculate remaining HP fractions.
            hp_fraction = (estimated_hp / max_hp).clamp(0.0, 1.0)

            # Calculate the value of this unit type for each player at each step.
            agent_unit_value = (
                hp_fraction * cost * agent_unit_mask.float()
            ).sum(dim=(1, 2))

            opponent_unit_value = (
                hp_fraction * cost * opponent_unit_mask.float()
            ).sum(dim=(1, 2))

            agent_values += agent_unit_value
            opponent_values += opponent_unit_value

        # Add the value of each player's unspent resources.
        agent_values += 0.5 * agent_resources
        opponent_values += 0.5 * opponent_resources

        # Calculate changes in asset value between consecutive observations.
        agent_value_change = agent_values[1:] - agent_values[:-1]
        opponent_value_change = opponent_values[1:] - opponent_values[:-1]

        # Step numbers, assuming obs[0] is the initial game state.
        # The first transition is therefore step 1.
        step_numbers = torch.arange(
            1,
            num_steps,
            dtype=torch.float32
        )

        # Apply time weighting to the agent's changes only.
        step_rewards = (
            agent_value_change / torch.sqrt(step_numbers)
            - opponent_value_change
        )

        # Sum rewards over the game.
        total_reward = step_rewards.sum()

        # Terminal outcome adjustments:
        # - Draw: replace total_reward with your draw penalty.
        # - Loss: multiply total_reward by 0.5.
        # - Win: leave total_reward unchanged.
        if agent_trajectory.winner is None:
            # Draw penalty.
            total_reward = torch.tensor(-10.0)
        elif agent_trajectory.winner != agent_player_num:
            # Loss penalty.
            total_reward *= 0.5

        return total_reward.item()

            
            
        
        
    