from dataclasses import dataclass

import torch
import numpy as np

from agents.base import Agent
from microrts_java import game_state

from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy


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
       
    def unit_info(self, plane_id):
        for name, info in self.unit_infos.items():
            if info["plane"] == plane_id:
                return info
        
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
        
        # TODO: WARNING: Partially observable environments also add planes in these same positions,
        # if we want to use them we will need to think about how we want to adjust this method.
        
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