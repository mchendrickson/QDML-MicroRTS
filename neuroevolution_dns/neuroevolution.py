import torch
import numpy as np
from conv_lstm import ConvLSTMCell
from evotorch.neuroevolution import NEProblem

from agents.base import Agent
from microrts_java import game_state
from game import Game, GameConfig
from gym_microrts import microrts_ai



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



# (probably) Final architecture:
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
        map_path="maps/8x8/basesWorkers8x8.xml",
        max_steps=200,
    ):
        self.map_path = map_path
        self.max_steps = max_steps

        super().__init__(
            objective_sense="max",
            network=ConvLSTMPolicy,
            network_args={
                "input_dim": 29,
                "hidden_dim": 16,
            },
            network_eval_func=self.evaluate_network,
            initial_bounds=(-0.1, 0.1),
            device="cpu",
        )

    def evaluate_network(self, network):
        agent = ConvLSTMAgent(policy=network, device="cpu")

        game = Game(
            agent,
            microrts_ai.lightRushAI,
            self.map_path,
            GameConfig(
                render=False,
                verbose=False,
                max_steps=self.max_steps,
            ),
        )

        winner = game.play()

        fitness = (
            1.0 if winner == 0
            # else 0.5 if winner is None
            else 0.0
        )

        return torch.tensor(fitness, dtype=torch.float32)
    
    
    
