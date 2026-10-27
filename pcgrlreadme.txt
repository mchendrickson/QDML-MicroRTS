PCGRL - generating MicroRTS AIs with reinforcement learning
============================================================

pcgrl.py trains a PPO agent (the "generator") that builds MicroRTS AIs. What it builds, and how it
builds it, comes from a content file chosen with --content (currently only utilityAI, in
utilityAI.py). Every generated AI is played against an opponent by main.py, and its win
rate is used as the reward: the generator learns to produce AIs that reach a target win rate.

Files
-----
  pcgrl.py        PPO training, generate/play modes, archive, link to main.py
  utilityAI.py    the utility-AI content: genome layout, MDP (observation, actions, reward)
  main.py         plays games (play) and measures win rates (win_rate)
  UtilityAI.java  the Java bot that plays a generated utility-AI genome (main.py compiles it)


Before you start
----------------
  1. Run everything from the repo root inside the virtual environment:
         .venv/bin/python pcgrl.py ...
     or activate it once per terminal:
         source .venv/bin/activate
  2. UtilityAI.java in the repo root is compiled automatically (into java_build/) before the first
     game, and again whenever it has changed. It needs javac on PATH. The compiled class comes before
     microrts.jar on the classpath, so it replaces any UtilityAI inside the jar.
  3. The agents/ package must be in the repo root. pcgrl.py loads every agents/*.py file except
     agents/java_bot.py (it needs microrts_java, which is not available; see SKIPPED_AGENT_FILES in
     pcgrl.py). Because of that, against a Python opponent such as RandomAgent the generated AI
     always plays as player 1.


Quick start
-----------
  Train:
      .venv/bin/python pcgrl.py --opponent RandomAgent

  Recommended longer run:
      .venv/bin/python pcgrl.py --opponent lightRushAI --total-timesteps 3000000

  Watch the training curves:
      .venv/bin/tensorboard --logdir runs        then open http://localhost:6006

  Generate new AIs with a trained generator:
      .venv/bin/python pcgrl.py --mode generate \
          --policy-path runs/<run_name>/agent.pt --targets 0.5

  Watch an AI play (opens a game window):
      .venv/bin/python pcgrl.py --mode play \
          --genome runs/<run_name>/archive/win_rate_0.55.json --opponent lightRushAI

  Show every flag:
      .venv/bin/python pcgrl.py --help


Flag syntax
-----------
  --name VALUE              e.g.  --num-envs 8
  --name V1 V2 ...          list flags, e.g.  --target-range 0.3 0.8
  --name / --no-name        on/off flags, e.g.  --both-sides  or  --no-both-sides
  Underscores in the names below become dashes on the command line (num_envs -> --num-envs).
  Flags that a mode does not use are ignored.


Output (training)
-----------------
  Every training run writes to  <runs-dir>/<content>__<exp-name>__<seed>__<unix time>/ :
      agent.pt                    trained generator, saved after every PPO update
      optimizer.pt                optimizer state, for continuing training with --resume
      events.out.tfevents.*       TensorBoard curves
      archive/win_rate_X.XX.json  best AI found for each win-rate range (0.05 = 0-10%, ...)
      config.json                 all flag values of the run
      tmp/                        genomes being evaluated right now (overwritten, ignore)

  Useful TensorBoard charts:
      pcgrl/target_error           |win rate - target| at each evaluation; should go DOWN
      episode/final_target_error   the same, at the end of each episode
      pcgrl/win_rate               mean win rate of the genomes being edited
      pcgrl/archive_bins           how many win-rate ranges have an archived AI
      charts/episodic_return       total reward per episode; should go UP
      charts/SPS                   steps per second (speed)


=====================================================================================================
FLAGS
=====================================================================================================

General
-------
  --content NAME            default: utilityAI
      Which content file to generate: <NAME>.py. It defines what is generated and the MDP.
      Example: --content utilityAI      (future: --content fsm, --content btree)

  --mode train|generate|play
                            default: train
      train     train the generator
      generate  create new AIs with a trained generator (needs --policy-path)
      play      watch one AI play in a window, then print its win rate (uses --genome)

  --exp-name NAME           default: pcgrl
      Name used in the run folder, to tell runs apart.  Example: --exp-name baseline_wide

  --seed N                  default: 1
      Random seed (starting genomes, targets, network initialisation).

  --torch-deterministic / --no-torch-deterministic
                            default: on
      Make cuDNN deterministic (reproducible, slightly slower on GPU).

  --cuda / --no-cuda        default: on
      Use the GPU if one is available.

  --track / --no-track      default: off
      Log the run to Weights and Biases (needs a wandb login).

  --wandb-project-name NAME default: cleanRL
  --wandb-entity NAME       default: none
      Weights and Biases project / team, only used with --track.

  --runs-dir DIR            default: runs
      Where training run folders are written.


Win-rate evaluation (how generated AIs are tested; used by train, generate and play)
-----------------------------------------------------------------------------------
  --opponent NAME           default: RandomAgent
      Who the generated AI plays against. Either a Java bot function from gym_microrts/microrts_ai.py
      or a Python Agent class from the agents package. Examples:
          Java bots:     passiveAI, randomAI, randomBiasedAI, workerRushAI, lightRushAI,
                         POWorkerRush, POLightRush, POHeavyRush, PORangedRush, naiveMCTSAI,
                         coacAI, mixedBot, rojo, izanagi, tiamat, droplet, mayari, guidedRojoA3N
          Python agents: RandomAgent   (agents/random_agent.py; the default; slower games than
                         Java bots because it picks its moves in Python every step)
      Note: agents/java_bot.py (JavaBotAgent) is not an opponent; it is a helper main.py uses, and
      pcgrl.py does not load it.
      Tip: pick an opponent the baseline sometimes beats, otherwise every win rate is 0 and the
      generator gets no learning signal. Check with  --mode play --genome baseline.

  --num-games N             default: 16
      Games played per evaluated AI. The win rate is a multiple of 1/N, so more games give a
      finer, less noisy reward but slower training.  Example: --num-games 8 (faster, noisier)

  --maps PATH [PATH ...]    default: maps/8x8/basesWorkers8x8A.xml ... basesWorkers8x8H.xml (8 maps)
      Maps cycled through, one per game. Java bots are deterministic, so different maps are what
      make repeated games differ.  Example: --maps maps/8x8/basesWorkers8x8.xml

  --max-steps N             default: 2000
      Maximum game length in game ticks. Unfinished games are draws. At 1000 many 8x8 games were
      cut off before they were decided; at 2000 almost all that will finish do. Lower = faster
      (mainly against Python agents such as RandomAgent, whose drawn games run the full length).

  --both-sides / --no-both-sides
                            default: on
      Alternate which player (0 or 1) the generated AI is, so neither start position is favoured.
      Against a Python agent (e.g. the default RandomAgent) the AI always plays player 1 regardless,
      because agents/java_bot.py is not loaded.

  --draw-score X            default: 0.0
      How much a draw counts towards the win rate (0 = only wins count, 0.5 = half a win).
      0 is the default because with 0.5 a stalemate (e.g. both sides stuck, nobody wins) scores exactly
      a target of 0.5, so the generator could aim for stalemates instead of balanced games.
      Example: --draw-score 0.5   gives credit to AIs that survive but don't win.

  --main-dir DIR            default: .  (repo root)
  --main-module NAME        default: main
      Where the main file is (DIR/NAME.py). It must provide win_rate(), play(), make_player(),
      is_python_agent() and player_name().


PCGRL environment (utilityAI content; how the generator edits genomes)
----------------------------------------------------------------------
  The genome is a 43 x 10 grid (430 cells). Each cell holds one of 35 tiles = 7 weights x 5 curves.

  --representation wide|narrow
                            default: wide
      wide    each step the generator picks a cell AND a tile (430 x 35 = 15050 choices)
      narrow  cells are visited row by row; each step the generator picks the tile (35 choices)
      An agent.pt only works with the representation it was trained with.

  --episode-steps N         default: 100       (wide only)
      Tile edits per episode. Small values suit --init baseline (small adjustments); with
      --init random use more, e.g. --episode-steps 430 (one edit per cell on average).

  --sweeps N                default: 1         (narrow only)
      Passes over the whole grid per episode (1 pass = 430 edits).

  --eval-every N            default: 20
      Edits between win-rate evaluations. Each evaluation gives the reward
      reward-scale * change of (1 - |win rate - target|); the other steps give 0.
      Smaller = more frequent rewards but slower training.
      The generator also sees each genome's last measured win rate (together with the target), so it
      knows whether the genome is currently too weak, too strong or on target. --mode generate
      measures win rates at the same points (start, every eval-every edits) so it sees the same.

  --init baseline|random    default: baseline
      What each episode's genomes start as: the hand-made baseline AI (economy -> barracks -> mixed
      army), or random tiles. baseline learns much faster: the generator adjusts a working AI
      instead of building one from noise.

  --target X                default: 0.5
      The target win rate of every episode.  Example: --target 0.7
      Use a negative value to sample a new target each episode from --target-range instead:
          --target -1 --target-range 0.3 0.8

  --target-range LOW HIGH   default: 0.1 0.9
      Only used with a negative --target: each episode's target win rate is drawn uniformly from
      this range.
      Example: --target-range 0.3 0.8

  --reward-scale X          default: 10.0
      Multiplier of the reward for getting closer to the target.

  --final-penalty X         default: 10.0
      At the end of every episode the generator also gets  -final-penalty * |win rate - target|.
      The other rewards only count how much closer a genome got, so a genome that ends far from
      the target would otherwise cost nothing; this makes ending close to the target what pays off.
      Example: with the defaults, ending at win rate 0.3 for target 0.5 costs -2.0.
      0 turns it off.


PPO (training algorithm; CleanRL defaults)
------------------------------------------
  --total-timesteps N       default: 500000
      Total environment steps (tile edits, counted over all envs). Training ends after
      total-timesteps / (num-envs * num-steps) updates. Time = total-timesteps / SPS.

  --num-envs N              default: 8
      Genomes edited in parallel. Each evaluation plays num-envs * num-games games.

  --num-steps N             default: 128
      Steps per env collected before each PPO update (batch = num-envs * num-steps).

  --learning-rate X         default: 0.0001
  --anneal-lr / --no-anneal-lr
                            default: on
      Adam learning rate; with anneal-lr it decreases linearly to 0 by the end of training.

  --gamma X                 default: 0.99      discount factor
  --gae-lambda X            default: 0.95      GAE lambda (spreads rewards back over earlier edits)
  --num-minibatches N       default: 4         minibatches per update epoch
  --update-epochs N         default: 4         passes over each batch per update
  --norm-adv / --no-norm-adv
                            default: on        normalise advantages
  --clip-coef X             default: 0.2       PPO ratio clipping
  --clip-vloss / --no-clip-vloss
                            default: on        clip the value loss as well
  --ent-coef X              default: 0.01      entropy bonus (exploration). Lower it (e.g. 0.001)
                                               if the entropy chart rises instead of falling.
  --vf-coef X               default: 0.5       weight of the value loss
  --max-grad-norm X         default: 0.5       gradient clipping
  --target-kl X             default: 0.02      stop an update early if the KL exceeds X
                                               (keeps policy updates small and stable)
  --hidden-size N           default: 256       width of the actor and critic networks
                                               (must match the agent.pt in generate mode)
  --resume FILE             default: none
      Continue training from an earlier run's agent.pt instead of a fresh generator, e.g.
          .venv/bin/python pcgrl.py --resume runs/<run_name>/agent.pt --total-timesteps 500000
      The new run gets its own folder; its global_step starts again at 0 and --total-timesteps is
      how many MORE steps to train. Use the same --content, --representation and --hidden-size as
      the earlier run (otherwise the network does not fit). Other flags may differ, e.g. a new
      --opponent to fine-tune against. The optimizer state (optimizer.pt, saved next to agent.pt
      since this option exists) is loaded too when present.


Generate mode  (--mode generate)
--------------------------------
  --policy-path FILE        required
      The trained generator, e.g. runs/<run_name>/agent.pt.
      Use the same --representation (and --hidden-size, --episode-steps/--sweeps) as in training.

  --targets X [X ...]       default: 0.5
      Target win rates to generate AIs for. Use the --target the generator was trained with, or
      values inside its --target-range if it was trained with --target -1.

  --n-per-target N          default: 2
      AIs generated per target.

  --greedy / --no-greedy    default: off
      Always take the most likely tile instead of sampling (less varied, often closer to target).

  --out-dir DIR             default: runs/generated
      Where the generated AIs are saved, as target_<target>_<n>.json (with their measured win rate).

  Example:
      .venv/bin/python pcgrl.py --mode generate --policy-path runs/<run>/agent.pt \
          --targets 0.5 --n-per-target 3 --opponent randomBiasedAI


Play mode  (--mode play)
------------------------
  --genome FILE|baseline    default: baseline
      The AI to watch: a genome JSON (archive/... or generated/...) or the hand-made baseline.

  --step-speed X            default: 50
      Maximum game ticks per second in the window (0 = as fast as possible).

  Also uses --opponent, --maps (the first map is shown), --max-steps, --num-games, --draw-score.

  Example:
      .venv/bin/python pcgrl.py --mode play --genome baseline --opponent workerRushAI


Using a generated AI elsewhere
------------------------------
  In Python (as a Java bot, e.g. as an opponent for your own agent):
      from functools import partial
      from gym_microrts import microrts_ai
      ai2s = [partial(microrts_ai.utilityAI, genome_path="runs/<run>/archive/win_rate_0.55.json")]

  In main.py:
      play(utility_player("runs/<run>/archive/win_rate_0.55.json"), microrts_ai.lightRushAI,
           map_path="maps/8x8/basesWorkers8x8.xml")

  In the microRTS GUI / tournaments: choose ai.utility.UtilityAI and set its GenomePath parameter
  (or start java with -Dutility.genome=/absolute/path/genome.json).
