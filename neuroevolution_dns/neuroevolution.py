from evotorch import operators
import torch
import numpy as np
from conv_lstm import ConvLSTMCell
from evotorch.neuroevolution import NEProblem
from evotorch.algorithms import SearchAlgorithm
from evotorch.algorithms.searchalgorithm import SinglePopulationAlgorithmMixin
from evotorch.algorithms.ga import ExtendedPopulationMixin

from agents.base import Agent
from microrts_java import game_state
from diversity.win_loss import WinLoss
from game import Game, GameConfig
from gym_microrts import microrts_ai
from diversity.evaluator import DiversityEvaluator



# I need the policy to take in an observation of shape (...map_dims, num_features) and output an
# action of shape (...map_dims, action_dims). The policy should be a convolutional LSTM that
# processes the observation and outputs the action. The convolutional layers should extract and
# compress spatial features from the observation (perhaps with help of embedding), and the LSTM
# should capture temporal dependencies in the sequence of observations.
#
# Aside from the observation, somehow we need to add resources to the input of the policy.
#
# The policy should be able to handle maps of different sizes. Also the policy will be trained by an
# evotorch NEProblem, so it will also be used in a fitness function that will calculate fitness
# through a combination of diversity metrics and win/loss. The fitness function will need to take in
# a recording of a complete game. The recording of the game will need to be acquired by a
# GameRecorder, and we'll need to subclass a custom Agent to play the game.
# class ConvLSTMPolicy(torch.nn.Module):



class ConvLSTMAgent(Agent):
    def __init__(self, policy=None, device="cpu"):
        self.policy = policy if policy is not None else ConvLSTMPolicy()
        self.device = torch.device(device)
        self.h_c = None

    def bind(self, client, utt, player):
        self.client = client
        self.player = player
        self.h_c = None  # reset at the start of every game
        self.policy.to(self.device)
        self.policy.eval()
        
    def act(self,
            obs: np.ndarray,    # shape: (h, w, 27)
            mask: np.ndarray,   # shape: (h * w, 78)
            ) -> np.ndarray:  # shape: (h * w * 7,)
        
        # Prepare obs and mask
        obs = self._modify_observation(obs).to(self.device)  # shape: (1, 29, h, w)
        batch_size, _, height, width = obs.shape
        mask = torch.as_tensor(mask,
                               dtype=torch.bool,
                               device=self.device).unsqueeze(0)  # shape: (1, h * w, 78)
        mask = mask.reshape(batch_size, height, width, 78).permute(0, 3, 1, 2) # mask: (batch, 78, h, w)
        
        # NN forward pass
        with torch.no_grad():
            actions, self.h_c = self.policy(
                obs,
                mask,
                self.h_c,
            )
        
        # TODO: Remove debug prints
        # cell_actions = actions.squeeze(0).permute(1, 2, 0).reshape(-1, 7)
        # print(
        #     np.bincount(
        #         cell_actions[:, 0].cpu().numpy(),
        #         minlength=6,
        #     )
        # )
        # active_cells = mask[:, 1:6].any(dim=1).reshape(-1)
        # print(
        #     np.bincount(
        #         cell_actions[active_cells, 0].cpu().numpy(),
        #         minlength=6,
        #     )
        # )
            
        # Prepare actions for output:
        actions = actions.squeeze(0)          # (7, h, w)
        actions = actions.permute(1, 2, 0)    # (h, w, 7)
        actions = actions.reshape(-1)         # (h * w * 7,)
        
        return actions.cpu().numpy().astype(np.int32)
        
    
    def _modify_observation(self, obs: np.ndarray) -> torch.Tensor:
        """
        Read the current game state from the Java client and return it as an observation.
        
        Different from gym microRTS, adds terrain and resources to the observation.
        Resources are broadcast to all cells, and terrain is a one-hot encoding of the terrain type
        for each cell.
        
        Instead of gym's (h, w, 27), this returns (h, w, 29), reshaped for torch (1, 29, h, w).
        """
        gs = game_state(self.client)
        
        # Broadcast resource to a feature plane.
        resources = gs.getPlayer(self.player).getResources()  # int
        resources = np.full_like(obs[:, :, 0], resources, dtype=np.float32)

        # Create a one-hot encoding feature plane for terrain.
        pgs = gs.getPhysicalGameState()
        walls = np.array([
            [pgs.getTerrain(x, y) == 1
             for x in range(pgs.getWidth())]
            for y in range(pgs.getHeight())
        ], dtype=np.float32)  # shape (h, w)
        
        # Add the new feature planes to the observation.
        obs = np.dstack([obs, resources, walls]).astype(np.float32, copy=False) # shape (h, w, 29)
        
        # Reshape for torch: (h, w, 29) -> (1, 29, h, w)
        obs = np.transpose(obs, (2, 0, 1))  # shape (29, h, w)

        return torch.from_numpy(obs).unsqueeze(0)  # shape (1, 29, h, w)



# (slightly out of date) Final architecture:
# IN: [action_mask: (h * w, 78)?]  (h, w, 29),   [H_t-1, C_t-1: (h/2, w/2, 16)]
#            |                       ↓                      |
#            |                  Conv2d 3x3                  |
#            |                       ↓                      |
#            |                     ReLU                     |
#            |                       ↓                      |
#            |         ┌--SKIP--(h, w, 16)                  |
#            |         |             ↓                      |
#            |         |        MaxPool2d 2x2               |
#            |         |             ↓                      |
#            |         |        (h/2, w/2, 16)              | 
#            |         |             ↓                      |
#            |         |          ConvLSTM <----------------┚
#            |         |             ↓  ┖----------------------> (h/2, w/2, 16)
#            |         |        (h/2, w/2, 16)                         | 
#            |         |             ↓                                 |
#            |         |        interpolate                            | 
#            |         |             ↓                                 |
#            |         |        (h, w, 16)                             | 
#            |         |             ↓                                 |
#            |         └----------> Cat                                |
#            |                       ↓                                 |
#            |                  (h, w, 32)                             | 
#            |                       ↓                                 |
#            |                  Conv2d 3x3                             | 
#            |                       ↓                                 |
#            |                  (h, w, 16)                             | 
#            |                       ↓                                 |
#            |                  Conv2d 1x1                             | 
#            |                       ↓                                 |
#            |                  split [6, 4, 4, 4, 4, 7, 49]           | 
#            |                       ↓                                 |
#            |                  [logits: (h, w, 6), (h, w, 4),         | 
#            |                   (h, w, 4), (h, w, 4), (h, w, 4),      | 
#            |                   (h, w, 7), (h, w, 49)]                |
#            |                       ↓                                 |
#            └----------------> Apply action mask to                   | 
#                               each of these logits                   | 
#                                    ↓                                 |
#                               [same logits dims]                     | 
#                                    ↓                                 |
#                               argmax each logits                     | 
#                                    ↓                                 ↓
# OUTPUT:                        (h * w * 7,)                         [H_t, C_t]
class ConvLSTMPolicy(torch.nn.Module):
    def __init__(self, input_dim=29, hidden_dim=16, kernel_size=3, num_layers=1,
                                              batch_first=True, bias=True, return_all_layers=False):
        super(ConvLSTMPolicy, self).__init__()
        
        self.conv_lstm = ConvLSTMCell(input_dim=hidden_dim, hidden_dim=hidden_dim, kernel_size=kernel_size, bias=bias)
        
        self.conv1 = torch.nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim,
                                                                           kernel_size=3, padding=1)
        self.maxpool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = torch.nn.Conv2d(in_channels=2 * hidden_dim,
                                                  out_channels=hidden_dim, kernel_size=3, padding=1)
        # 78 = 6 + 4 + 4 + 4 + 4 + 7 + 49
        self.conv3 = torch.nn.Conv2d(in_channels=hidden_dim, out_channels=78, kernel_size=1)
        
    def forward(self,
                x: torch.Tensor,
                mask: torch.Tensor,
                h_c_prev: tuple[torch.Tensor, torch.Tensor] | None = None
                                        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Learn spatial features, save them for use in skip connection
        conv1_out = torch.relu(self.conv1(x))  # shape: (batch, hidden_dim, h, w)
        
        # Shrink spatial dimensions for LSTM
        pooled = self.maxpool(conv1_out)  # shape: (batch, hidden_dim, h/2, w/2)
        
        if h_c_prev is None or h_c_prev[0].shape != pooled.shape:
            h_c_prev = (
                torch.zeros_like(pooled),
                torch.zeros_like(pooled),
            )
            
        # Process temporal features. shape: (batch, hidden_dim, h/2, w/2)      
        h_next, c_next = self.conv_lstm(pooled, h_c_prev)
        conv_lstm_out = h_next
        
        # Upsample to original spatial dimensions. shape: (batch, hidden_dim, h, w)
        upsampled = torch.nn.functional.interpolate(conv_lstm_out,
                                                          size=conv1_out.shape[-2:], mode='nearest')
        
        # Process skip connection to restore fine-grained spatial features.
        skip_out = torch.cat([upsampled, conv1_out], dim=1) # shape: (batch, hidden_dim + hidden_dim, h, w)
        conv2_out = torch.relu(self.conv2(skip_out))  # shape: (batch, hidden_dim, h, w)
        
        # Final convolution to get logits for each action component. shape: (batch, 78, h, w)
        logits = self.conv3(conv2_out)
        
        # Apply the mask to the logitss
        sizes = [6, 4, 4, 4, 4, 7, 49]
        logit_parts = torch.split(logits, sizes, dim=1)  # Split along the channel dimension
        mask_parts = torch.split(mask, sizes, dim=1)  # Split the mask similarly
        actions = []
        for component_logits, component_mask in zip(logit_parts, mask_parts):
            masked_logits = component_logits.masked_fill(
                ~component_mask,
                torch.finfo(component_logits.dtype).min,
            )
            actions.append(masked_logits.argmax(dim=1)) # Deterministic action selection.
        actions = torch.stack(actions, dim=1)   # shape: (batch, 7, h, w)
            
        return actions, (h_next, c_next)


class ConvLSTMProblem(NEProblem):
    def __init__(
        self,
        map_path="maps/8x8/basesWorkers8x8Obstacle.xml",
        max_steps=200,
        opponent=microrts_ai.lightRushAI,
        device=None,
        evaluator: DiversityEvaluator = None,
    ):
        self.map_path = map_path
        self.max_steps = max_steps
        self.opponent = opponent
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

        super().__init__(
            objective_sense="max",
            network=ConvLSTMPolicy,
            network_args={
                "input_dim": 29,
                "hidden_dim": 16,
            },
            network_eval_func=self.evaluate_network,
            initial_bounds=(-0.1, 0.1),
            eval_data_length=max(0, len(self.evaluator.metrics) - 1),
            device=self.policy_device,
        )

    def evaluate_network(self, network):
        agent = ConvLSTMAgent(policy=network, device=self.policy_device)

        game = Game(
            agent,
            self.opponent,
            self.map_path,
            GameConfig(
                render=False,
                verbose=False,
                max_steps=self.max_steps,
            ),
        )
        score = self.evaluator.evaluate(game)[0]
        
        fitness = score[-1] # NOTE: Assuming the last score is win/loss, first scores are diversity metrics
        behavior_descriptor = score[:-1] # NOTE: Assuming the first scores are diversity metrics, last score is win/loss
        
        eval_result = torch.tensor(
            [fitness, *behavior_descriptor],
            dtype=torch.float32,
        )
        return eval_result
    
    
class DominatedNoveltySearch(
    SearchAlgorithm,
    SinglePopulationAlgorithmMixin,
    ExtendedPopulationMixin
):

    def __init__(
        self,
        problem,
        operators,
        popsize=10,
        k=5,
        archive_threshold=0.1,
        max_archive_size=10000,
        **kwargs,
    ):
        if popsize < 1:
            raise ValueError("popsize must be positive")
        if k < 1:
            raise ValueError("k must be positive")
        if archive_threshold < 0:
            raise ValueError("archive_threshold must be non-negative")
        if max_archive_size < 1:
            raise ValueError("max_archive_size must be positive")

        SearchAlgorithm.__init__(self, problem, **kwargs)
        SinglePopulationAlgorithmMixin.__init__(self)
        ExtendedPopulationMixin.__init__(self,
            operators=operators,
            re_evaluate=True,
        )
        self.popsize = popsize
        self._population = problem.generate_batch(popsize)
        descriptor_dim = problem.eval_data_length
        if descriptor_dim < 1:
            raise ValueError(
                "DNS requires problem.eval_data_length to contain the behavior "
                "descriptor length"
            )
        self.desc_archive = torch.empty(
            (0, descriptor_dim),
            dtype=problem.eval_dtype,
            device=problem.device,
        )
        self.fitness_archive = torch.empty(
            (0,),
            dtype=problem.eval_dtype,
            device=problem.device,
        )
        self.k = k
        self.archive_threshold = float(archive_threshold)
        self.max_archive_size = int(max_archive_size)

    @property
    def population(self):
        return self._population
        
    def _step(self):
        extended_pop = self._make_extended_population()
        
        fitness = extended_pop.evals[:, 0].as_subclass(torch.Tensor)
        descriptors = extended_pop.evals[:, 1:].as_subclass(torch.Tensor)
        
        novelty_scores = self._compute_novelty(descriptors)
        
        ranks = self._compute_dominated_ranks(fitness, novelty_scores)
        
        selected_indices = self._select_survivors(
            ranks,
            fitness,
            novelty_scores,
        )
        self._population = extended_pop[selected_indices]
        
        self.update_archive(descriptors, fitness)
        
    def _compute_novelty(self, descriptors: torch.Tensor) -> torch.Tensor:
        """Return mean distance to each candidate's nearest behavior neighbors."""
        if descriptors.ndim != 2:
            raise ValueError("descriptors must have shape (population, descriptor_dim)")
        descriptors = descriptors.as_subclass(torch.Tensor)

        archive_size = self.desc_archive.shape[0]
        reference = torch.cat((self.desc_archive, descriptors), dim=0)
        distances = torch.cdist(descriptors, reference)

        # The final part of reference is the current population. Exclude each
        # candidate's distance to itself from its neighborhood.
        current_indices = torch.arange(
            descriptors.shape[0],
            device=descriptors.device,
        )
        distances[
            current_indices,
            archive_size + current_indices,
        ] = torch.inf

        available_neighbors = reference.shape[0] - 1
        if available_neighbors < 1:
            return torch.zeros(
                descriptors.shape[0],
                dtype=descriptors.dtype,
                device=descriptors.device,
            )

        neighbor_count = min(self.k, available_neighbors)
        return distances.topk(neighbor_count, largest=False).values.mean(dim=1)
    
    
    def _compute_dominated_ranks(
        self,
        fitness: torch.Tensor,
        novelty_scores: torch.Tensor,
    ) -> torch.Tensor:
        """Count how many candidates dominate each candidate."""
        if fitness.ndim != 1 or novelty_scores.ndim != 1:
            raise ValueError("fitness and novelty_scores must be one-dimensional")
        if fitness.shape != novelty_scores.shape:
            raise ValueError("fitness and novelty_scores must have matching shapes")

        at_least_as_good = (
            (fitness[:, None] >= fitness[None, :])
            & (novelty_scores[:, None] >= novelty_scores[None, :])
        )
        strictly_better = (
            (fitness[:, None] > fitness[None, :])
            | (novelty_scores[:, None] > novelty_scores[None, :])
        )
        dominates = at_least_as_good & strictly_better
        return dominates.sum(dim=0)
    
    def _select_survivors(
        self,
        ranks: torch.Tensor,
        fitness: torch.Tensor,
        novelty_scores: torch.Tensor,
        count=None,
    ) -> torch.Tensor:
        """Select survivors by rank, then novelty, then fitness."""
        count = self.popsize if count is None else int(count)
        if count < 1 or count > ranks.numel():
            raise ValueError("count must be between 1 and the number of candidates")
        order = sorted(
            range(ranks.numel()),
            key=lambda index: (
                int(ranks[index].item()),
                -float(novelty_scores[index].item()),
                -float(fitness[index].item()),
            ),
        )
        selected = order[:count]
        return torch.tensor(
            selected,
            dtype=torch.long,
            device=ranks.device,
        )
    
    def update_archive(self, descriptors: torch.Tensor, fitness: torch.Tensor):
        """Add sufficiently novel behavior descriptors to the archive."""
        if descriptors.ndim != 2 or fitness.ndim != 1:
            raise ValueError("descriptors must be 2D and fitness must be 1D")
        if descriptors.shape[0] != fitness.shape[0]:
            raise ValueError("descriptors and fitness must have matching lengths")

        accepted_descriptors = []
        accepted_fitness = []
        archive = self.desc_archive

        for descriptor, candidate_fitness in zip(descriptors, fitness):
            if archive.shape[0] == 0:
                is_novel = True
            else:
                nearest_distance = torch.cdist(
                    descriptor.unsqueeze(0),
                    archive,
                ).min()
                is_novel = bool(nearest_distance.item() >= self.archive_threshold)

            if is_novel:
                accepted_descriptors.append(descriptor.detach())
                accepted_fitness.append(candidate_fitness.detach())
                archive = torch.cat((archive, descriptor.detach().unsqueeze(0)), dim=0)

        if accepted_descriptors:
            self.desc_archive = archive
            self.fitness_archive = torch.cat(
                (
                    self.fitness_archive,
                    torch.stack(accepted_fitness),
                ),
                dim=0,
            )

        if self.desc_archive.shape[0] > self.max_archive_size:
            keep = self._most_novel_archive_indices(self.max_archive_size)
            self.desc_archive = self.desc_archive[keep]
            self.fitness_archive = self.fitness_archive[keep]

    def _most_novel_archive_indices(self, count: int) -> torch.Tensor:
        """Return indices preserving the most diverse archive descriptors."""
        distances = torch.cdist(self.desc_archive, self.desc_archive)
        distances.fill_diagonal_(torch.inf)
        archive_novelty = distances.min(dim=1).values
        return torch.topk(archive_novelty, count, largest=True).indices
