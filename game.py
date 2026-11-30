import time
from dataclasses import dataclass, field
from collections.abc import Callable

import numpy as np
from gym_microrts.envs.vec_env import MicroRTSBotVecEnv, MicroRTSGridModeVecEnv

from agents import Agent, JavaBotAgent
from recorder.recorder import GameRecorder
from diversity import Metric
from diversity.diversity_metrics import EarlyEconomyVsLateEconomy, RangedVsMelee, WorkersVsCombatants, HeavyVsLight, NumberOfBarracks
# from diversity.win_loss import WinLoss


@dataclass(frozen=True)
class GameConfig:
    """
    Configuration for a single game.
    
    max_steps: maximum number of game steps before the game ends in a draw.
    render: whether to open a MicroRTS game window and show the game as it progresses.
    step_speed: maximum steps per second when rendering (0 = as fast as possible).
    verbose: print the result when the game ends.
    reward_weights: weights for the different reward signals, used to compute the final reward for
                   Python agents.
    reward_weight: Returns reward_weights as a numpy array of shape (6,) with dtype float32
                   [win/loss, resources gathered, workers produced, buildings produced,
                   attacks/damage, combat units produced].
    """
    max_steps: int = 2000
    render: bool = True
    step_speed: float = 0.0
    verbose: bool = True
    reward_weights: tuple[float, ...] = (10.0, 1.0, 1.0, 0.2, 1.0, 4.0)
    metrics: list[Metric] = field(default_factory=lambda: [
        HeavyVsLight(),
        RangedVsMelee(),
        WorkersVsCombatants(),
        EarlyEconomyVsLateEconomy(),
        NumberOfBarracks(),
        # WinLoss(),
    ])
    
    @property
    def reward_weight(self) -> np.ndarray:
        return np.asarray(self.reward_weights, dtype=np.float32)


@dataclass(frozen=True)
class UnitPlaneIDs:
    """The plane IDs for the different unit types in the observation."""
    _IDs: dict[int, str] = field(default_factory=lambda: {
        # unit type: 13 = none
        14: "Resource",
        15: "Base",
        16: "Barracks",
        17: "Worker",
        18: "Light",
        19: "Heavy",
        20: "Ranged",
    })

    def __getitem__(self, key):
        # Check if the key is an int or a string, and return the corresponding value from the dictionary
        if isinstance(key, int):
            return self._IDs.get(key, None)
        elif isinstance(key, str):
            for k, v in self._IDs.items():
                if v == key:
                    return k
            return None


class GameInfo:
    """
    Information about the game, including the environment, unit stats, and feature planes.
    
    Map height and width are available from env.height and env.width. The unit cost and max HP masks
    are generated on demand and cached for future use.
    
    Information will be available during and after the game, until reset() is called.
    
    Attributes:
        env: The MicroRTS environment for the game.
        num_planes: The number of feature planes in the observation.
        unit_planes: The plane IDs for the different unit types in the observation.
        unit_stats: A dictionary containing the cost and max HP for each unit type in the game
    """
    def __init__(self,
                 env: MicroRTSGridModeVecEnv,
                 unit_plane_ids: UnitPlaneIDs = UnitPlaneIDs()
                 ):
        self.env = env
        self.height = env.height
        self.width = env.width
        self.num_planes = sum(env.num_planes)
        self.unit_planes = unit_plane_ids
        self.unit_stats = {
            unit_type.name: {
                                "cost": unit_type.cost,
                                "max_hp": unit_type.hp
                            } for unit_type in env.real_utt.getUnitTypes()
        }
        self._unit_cost_mask = None  # Will be generated on demand
        self._unit_max_hp_mask = None  # Will be generated on demand        
        
    @property
    def get_unit_cost_mask(self):
        """
        Generate a mask for unit resource costs.
        Returns:
            A numpy array of shape (1, height, width, num_planes), dtype: float32, containing the
            unit costs.
        """
        if self._unit_cost_mask is None:
            self._unit_cost_mask = self.generate_unit_mask(stat="cost")
        return self._unit_cost_mask

    @property
    def get_unit_max_hp_mask(self):
        """
        Generate a mask for unit max HP based on the unit stats.
        
        Ensures HP values are no higher than 4, as that is what the observation format can represent.
        The mask is inverted to 1.0 / max_hp so it can be used to compute HP percentage later.
        
        Returns:
            A numpy array of shape (1, height, width, num_planes), dtype: float32
        """
        if self._unit_max_hp_mask is None:
            self._unit_max_hp_mask = self.generate_unit_mask(stat="max_hp",
                                                             processor=lambda x: 1.0 / min(x, 4))  # clamp to 4 and invert so we can use it to get hp percentage later
        return self._unit_max_hp_mask

    def generate_unit_mask(self, stat: str, processor: Callable = None):
        """
        Generate a mask for unit stats based on the unit stats.
        
        stat: The stat to generate the mask for (e.g., "cost", "max_hp").
        processor: A function to apply to each stat value before generating the mask.
        
        Returns:
            A numpy array of shape (1, height, width, num_planes), dtype: float32
        """
        stat_mask = np.ones((1, self.env.height, self.env.width, self.num_planes), dtype=np.float32)
        for unit_name, stats in self.unit_stats.items():
            plane_id = self.unit_planes[unit_name]
            value = stats[stat]
            if processor is not None:
                value = processor(value)
            stat_mask[:, :, :, plane_id] = value
            
        return stat_mask
    
    def reset(self,
              env: MicroRTSGridModeVecEnv,
              keep_unit_info: bool = True):
        """
        Reset the game environment and game info. The old env can be kept by passing it
        to this method. In that case, the env's reset method is called to start a new game.
        If a different environment is passed, it will replace the current one and reset it to start
        a new game. In that case, the unit info (unit_planes and unit_stats) can optionally be kept
        or regenerated from the new env's unit type table.
        """
        if self.env is not env:
            
            # Replace the environment with a new one and reset the game info
            self.env = env
            self.height = env.height
            self.width = env.width
            self.num_planes = sum(env.num_planes)
            
            if not keep_unit_info:
                self.unit_planes = UnitPlaneIDs()
                self.unit_stats = {
                    unit_type.name: {
                                        "cost": unit_type.cost,
                                        "max_hp": unit_type.hp
                                    } for unit_type in env.real_utt.getUnitTypes()
                }
                self._unit_cost_mask = None
                self._unit_max_hp_mask = None
            
        # Start a new game in the environment
        return self.env.reset()


class Game:
    def __init__(self,
                 p0: Agent | Callable | None,  # TODO: Allow for multiple players and maybe maps to be specified so the env can be kept.
                 p1: Agent | Callable | None,
                 map_path: str,
                 config: GameConfig,
                 reuse_env: bool = False):
        """
        Represents a single game between two players.
        
        p0, p1:   The two players, either a Python agent (subclass of Agent) or a Java bot function.
                If None is passed, it is expected that players will be set before play() is called.
        map_path:  Path to the XML map file to play on.
        config:   Configuration for the game, including max_steps, render, step_speed, verbose, and
                  reward_weight.
        reuse_env: If True, the same MicroRTSGridModeVecEnv will be reused for multiple games. 
        """
        self.p0 = p0
        self.p1 = p1
        self.map_path = map_path
        self.config = config
        self.reuse_env = reuse_env
        
    def play(
        self,
        recorder: GameRecorder | None = None,
        frame_callback: Callable[[np.ndarray], None] | None = None,
    ) -> int | None:
        """
        Play one game between self.p0 and self.p1 and return the winner (0, 1, or None for a
        draw/timeout).
        
        recorder:  Object that records the game before and after each step. (Optional)
        frame_callback: Called with an RGB frame after each rendered step. (Optional)
        
        Raises:
            ValueError: If both players are not set before calling play().
        """
        if self.p0 is None or self.p1 is None:
            raise ValueError("Both players must be set before calling play().")
        
        if self.reuse_env and hasattr(self, "info"):
            envs = self.info.env
        else:
            envs = self._make_env()
        
        if not hasattr(self, "info"):
            self.info = GameInfo(envs)
            
        try:
            agents = self._init_agents(envs)
            
            # Start a new game. Returns observations of shape (num_envs, 16, 16, 27), one per Python
            # agent's slot (dummy values for bot-vs-bot)
            obs = self.info.reset(envs)  #obs = envs.reset()
            
            total_rewards = np.zeros(envs.num_envs)  # Sum of each slot's weighted rewards over game
            winner = None  # Stays None if the game ends in a draw or hits max_steps
            
            for step in range(self.config.max_steps):
                if frame_callback is not None:
                    frame_callback(envs.render("rgb_array"))
                if self.config.render:
                    envs.render()  # opens/updates the MicroRTS game window
                    step_start = time.monotonic()
                
                actions = self._choose_actions(envs, agents, obs)
                obs, reward, done, infos = self._record_and_step(envs, actions, recorder)
                
                total_rewards += reward
    
                if done.any():               
                    winner = self._game_over(step, total_rewards, infos)
                    break
                
                # Guarantee each step takes at least 1/step_speed seconds when rendering.
                if self.config.render and self.config.step_speed > 0:
                    time.sleep(
                           max(0.0, 1.0 / self.config.step_speed - (time.monotonic() - step_start)))
            
            return winner
        
        finally:
            # Close only the Java game client. envs.close() would also shut down the JVM, which
            # can't be restarted in the same process, so it would make every later game in this
            # process fail. The JVM shuts down at process exit.
            if not self.reuse_env:
                envs.vec_client.close()
                
    def __del__(self):
        """Close the Java game client when this Game object is deleted."""
        if hasattr(self, "info"):
            self.info.env.vec_client.close()

    def _make_env(self) -> MicroRTSGridModeVecEnv | MicroRTSBotVecEnv:
        """Build the env that matches the kinds of players given."""
        
        common = dict(max_steps=self.config.max_steps,
                      render_theme=2,
                      map_paths=[self.map_path],
                      reward_weight=self.config.reward_weight)
        
        # Self-play: one game takes two env slots, slot 0 = player 0, slot 1 = player 1. If player 0
        # is a Java bot, play() wraps it in a JavaBotAgent, since the env can only seat Java bots as
        # player 1
        if Agent.is_py(self.p1):
            return MicroRTSGridModeVecEnv(num_selfplay_envs=2, num_bot_envs=0, ai2s=[], **common)
        
        # Python agent vs. Java bot: one env slot for the agent, the bot plays player 1 inside Java
        if Agent.is_py(self.p0):
            return MicroRTSGridModeVecEnv(
                                      num_selfplay_envs=0, num_bot_envs=1, ai2s=[self.p1], **common)
        
        # Both Java bots: the env runs both sides itself and ignores the actions passed to step()
        return MicroRTSBotVecEnv(ai1s=[self.p0], ai2s=[self.p1], **common)
    
    #NOTE: MUST BE CALLED AT THE BEGINNING OF EVERY GAME WHEN REUSING ENV'S AND STUFF. SOME AGENTS
    # RELY ON BIND TO RESET THEIR STATE.
    def _init_agents(self,
                     envs: MicroRTSGridModeVecEnv | MicroRTSBotVecEnv) -> list[Agent]:
        """
        Initialize the agents for the game, binding them to the environment's render client and unit
        type table.
        
        envs: The environment in which the game is being played.
        
        Returns:
            List of Python agents in this game, paired with their env slot (one slot per Python
            agent, in player order).
        """
        # Prevent java bot factories from being overwritten by JavaBotAgent wrappers so they can be
        # reused in later games. Warning: subclasses of Agent could still be mutated depending on
        # how they're implemented.
        p0, p1 = self.p0, self.p1
        
        # Java bot vs. Python agent: the bot plays player 0 through a Python wrapper in the
        # self-play env
        if not Agent.is_py(p0) and Agent.is_py(p1):  
            p0 = JavaBotAgent(p0, envs.render_client, envs.real_utt, player=0)
        
        # Agents that read the Java game state (e.g. ControllerAgent) need the client
        for player, index in ((p0, 0), (p1, 1)):
            if hasattr(player, "bind"):
                player.bind(envs.render_client, envs.real_utt, player=index)
                
        # Python agents in this game, paired with their env slot (one slot per Python agent, in
        # player order). Note python agents can also include java bots wrapped in the JavaBotAgent
        # class. Unwrapped Java bots are not included, since they handle their own actions
        # internally.
        return [p for p in (p0, p1) if Agent.is_py(p)]
    
    
    def _choose_actions(self,
                        envs: MicroRTSGridModeVecEnv | MicroRTSBotVecEnv,
                        agents: list[Agent],
                        obs: np.ndarray):
        if not agents:  
            return [[]]     # Bot-vs-bot: the Java bots choose their own actions.
        
        # shape (num_envs, h * w, 78), which says which options are legal for each slot's player
        mask = envs.get_action_mask()
        
        # shape (num_envs, 1792)
        return np.stack([agent.act(obs[i], mask[i]) for i, agent in enumerate(agents)])
    
    
    def _record_and_step(self,
              envs: MicroRTSGridModeVecEnv | MicroRTSBotVecEnv,
              actions: np.ndarray,
              recorder: GameRecorder | None):
        """
        Advance the game and record the transition.

        actions: (shape: (num_envs, 1792)).
        
        Returns:
            obs:   Next observations for each player (shape: (num_envs, 16, 16, 27)).
            reward: Weighted rewards for this step from each player's point of view
                    (shape: (num_envs,)).
            done:  Boolean array indicating if the game has ended for each player
                   (shape: (num_envs,)).
            infos:  List of dictionaries containing additional information for each player.
        """
        # Let the recorder see the game before this step
        if recorder is not None:
            recorder.before_step(envs.render_client)
        
        # Advance the game one tick. Any Java bot picks its own moves internally.
        obs, reward, done, infos = envs.step(actions)
        
        # Let the recorder see which actions this step started
        if recorder is not None:
            recorder.after_step(envs.render_client)
            
        return obs, reward, done, infos
    
    
    def _game_over(self,
                   step: int,
                   total_rewards: np.ndarray,
                   infos: list[dict]) -> int | None:
        
        # Slot 0 is always player 0's point of view: win/loss is +1 if player 0 won, -1 if player 1
        # won
        win_loss = infos[0]["raw_rewards"][0]
        winner = 0 if win_loss > 0 else 1 if win_loss < 0 else None
        
        if self.config.verbose:
            print(f"Game over after {step + 1} steps, winner: {'draw' if winner is None else f'player {winner}'}")
            
            # Only meaningful for Python agents
            print(f"Total reward per slot: {np.round(total_rewards, 1)}")

        return winner