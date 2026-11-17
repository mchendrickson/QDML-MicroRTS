import time
from dataclasses import dataclass, field
from collections.abc import Callable

import numpy as np
from gym_microrts.envs.vec_env import MicroRTSBotVecEnv, MicroRTSGridModeVecEnv

from agents import Agent, JavaBotAgent
from recorder.recorder import GameRecorder
from diversity import Metric, HeavyVsLight
from diversity.example_metrics import EarlyEconomyVsLateEconomy, RangedVsMelee, WorkersVsCombatants
from diversity.win_loss import WinLoss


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
        # WinLoss(),
    ])
    
    @property
    def reward_weight(self) -> np.ndarray:
        return np.asarray(self.reward_weights, dtype=np.float32)


class Game:
    def __init__(self,
                 p0: Agent | Callable,
                 p1: Agent | Callable,
                 map_path: str,
                 config: GameConfig):
        """
        Represents a single game between two players.
        
        p0, p1:   The two players, either a Python agent (subclass of Agent) or a Java bot function.
        map_path:  Path to the XML map file to play on.
        config:   Configuration for the game, including max_steps, render, step_speed, verbose, and
                  reward_weight.
        """
        self.p0 = p0
        self.p1 = p1
        self.map_path = map_path
        self.config = config
        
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
        """
        envs = self._make_env()
        
        try:
            agents = self._init_agents(envs)
            
            # Start a new game. Returns observations of shape (num_envs, 16, 16, 27), one per Python
            # agent's slot (dummy values for bot-vs-bot)
            obs = envs.reset()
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
            envs.vec_client.close()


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