# Smart Dice Board Game: Reinforcement Learning

Reinforcement Learning course project by **Ahmed Ashraf**.

**▶ Play it in your browser: https://ahmedashrafmm.github.io/smart-dice-board-game-rl/**

A snakes-and-ladders board game in which **the player chooses the dice value (1–6)**. Five agents learn to win it by
trial and error only: no shortest-path algorithm is given to them. Afterwards they are compared with each other and with the
exact BFS optimum.

| | |
|---|---|
| **Notebook** | [`notebooks/Smart_Dice_Board_Game_RL.ipynb`](notebooks/Smart_Dice_Board_Game_RL.ipynb): environment, agents, experiments, plots, challenges, report answers and an interactive GUI |
| **Playable web game** | [play online](https://ahmedashrafmm.github.io/smart-dice-board-game-rl/) or open [`docs/index.html`](docs/index.html): one file, no installation; the agents train live in the browser |
| **Presentation** | [`presentation/Smart_Dice_Game_Presentation.pptx`](presentation/Smart_Dice_Game_Presentation.pptx) (10 minutes, with speaker notes) |

## The problem as an MDP

| | |
|---|---|
| **State** | the current square, 1 … N |
| **Action** | the dice value, 1 … 6 |
| **Transition** | move forward; a ladder lifts you up, a snake drops you down; a roll past N is invalid and the agent stays |
| **Reward** | −1 per roll, −10 for an invalid roll, +100 at the goal (the "min-rolls" reward, see below) |
| **Episode** | ends at square N, or is truncated after 4·N rolls |

The game is implemented as a custom Gymnasium environment (`DiceBoardEnv`) and passes Gymnasium's `check_env`.

## Agents

| Agent | Family | Implementation |
|---|---|---|
| Q-Learning | tabular, off-policy TD | from scratch, ε-greedy (1.0 → 0.05) |
| SARSA | tabular, on-policy TD | from scratch, ε-greedy (1.0 → 0.05) |
| DQN | deep, value-based | Stable-Baselines3, 64×64 MLP, replay buffer, target network |
| PPO | deep, actor-critic | Stable-Baselines3, 64×64 MLP, clip 0.2, GAE λ = 0.95 |
| A2C | deep, actor-critic | Stable-Baselines3, 64×64 MLP |

## Results

Three boards: 30 squares (3 snakes, 3 ladders), 50 squares (5 + 5) and 100 squares (8 + 8). After training, each agent
plays 100 greedy games (no exploration).

**Every agent won 100 % of its test games in the optimal number of rolls on every board** (4, 6 and 9 rolls).
The difference is learning speed: training episodes until, over the last 100 episodes, ≥ 95 % are won with at most 1.5 × the
optimal rolls.

| Agent | 30 squares | 50 squares | 100 squares | Train time (100 sq.) |
|---|---:|---:|---:|---:|
| Q-Learning | 1,147 | 2,186 | 6,478 | 8 s |
| SARSA | 1,159 | 2,210 | 6,419 | 6 s |
| DQN | 1,052 | 1,088 | 1,312 | 151 s |
| PPO | **265** | **247** | **215** | 223 s |
| A2C | 710 | 501 | 488 | 168 s |

### Reward design

With the brief's rewards (ladder +20, snake −20), some boards contain a ladder-snake loop that pays more than winning.
On the 100-square board, the best return of a fast win is **176**, while looping for 4·N rolls returns **3,218**. An agent
that maximises that reward is supposed to loop. The project therefore uses the **min-rolls** reward (every roll costs −1).
Exact dynamic programming confirms that looping never beats finishing under it, on all three boards.

### Challenge 1: random dice (50-square board)

* **One random roll:** there are no decisions, so the agent can only evaluate. TD(0) learns an expected game length of
  25.40 rolls from square 1; the exact Markov-chain value is 25.69.
* **Two random rolls, pick one:** the exact optimum from value iteration is **12.36** expected rolls.
  Over 2,000 games: DQN 12.46 · SARSA 12.93 · Q-Learning 13.00 · A2C 13.33 · PPO 16.36. All agents won 100 % of games.

### Challenge 3: a new board every episode

PPO is trained on a pool of boards and tested on 100 unseen boards. The observation design decides whether it generalises:

| Observation | Training boards | Unseen boards won | Rolls / optimal |
|---|---:|---:|---:|
| position only (blind to the board) | 200 | 72 % | 11.02 |
| full board layout | 200 | 76 % | 9.84 |
| local: where each dice value would land | 200 | **100 %** | **1.02** |
| full board layout | 5 | 51 % | 18.10 |
| local | 5 | 93 % | 3.65 |

The local, board-independent description of the choices generalises. The full layout tends to be memorised.

## Running the notebook

Python ≥ 3.10. In Colab or locally:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Smart_Dice_Board_Game_RL.ipynb
```

The full experiments take about 35–50 minutes on a CPU. For the GUI only, run sections 0–5 and then section 15.

## Playing the web game

Play it at **https://ahmedashrafmm.github.io/smart-dice-board-game-rl/**, or download [`docs/index.html`](docs/index.html)
and open it in any modern browser. You can choose any board size from 20 to
200 squares, the dice rule (classic, or two random rolls) and the mode (solo, race the AI, or watch the AI). You can pick
any of the five agents, which train live. There are also hints, the BFS optimal route, the model's roll on every square,
live learning curves and a model arena.

In the browser, Q-Learning and SARSA follow the notebook exactly. DQN, PPO and A2C are JavaScript re-implementations
with the notebook's Stable-Baselines3 settings, so their numbers can differ slightly from the notebook's.

## License

MIT, see [LICENSE](LICENSE).
