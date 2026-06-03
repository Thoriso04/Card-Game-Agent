import numpy as np
import random
from env import CardGameEnv
from Agent import DQNAgent
from Heuristic import RandomAgent, HeuristicAgent

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

NUM_EPISODES = 10_000
LOG_INTERVAL = 100
TARGET_UPDATE = 100


def run_game(env, agent_0, agent_1):
    """
    Run one full game between two agents.
    agent_0 is always player 0; agent_1 is player 1.
    Returns the index of the winner (0 or 1).
    """
    state = env.reset()
    done = False
    max_steps = 500  # prevent infinite games

    for _ in range(max_steps):
        if done:
            break
        player = env.current_player
        legal = env.get_legal_actions(player)

        if player == 0:
            action = agent_0.select_action(
                state, legal,
                hand=env.hands[0],
                top_card=env.discard_pile[-1]
            )
        else:
            action = agent_1.select_action(
                state, legal,
                hand=env.hands[1],
                top_card=env.discard_pile[-1]
            )

        state, reward, done, info = env.step(action)

    return info.get('winner', -1)


def train():
    """
    Train the DQN agent via self-play and log win rate every 100 episodes.
    Returns the trained agent and win rate history.
    """
    env = CardGameEnv(num_players=2)
    sample_state = env.reset()
    state_dim = sample_state.shape[0]
    action_dim = 55  # 54 card slots + 1 draw action

    agent = DQNAgent(state_dim, action_dim)
    opponent = RandomAgent()

    win_history = []
    avg_cards_history = []
    episode_wins = 0
    episode_cards_left = []

    print(f"State dim: {state_dim}, Action dim: {action_dim}")
    print("Training started...\n")

    for ep in range(NUM_EPISODES):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done and steps < 500:
            player = env.current_player
            legal = env.get_legal_actions(player)

            if player == 0:
                action = agent.select_action(state, legal)
            else:
                action = opponent.select_action(
                    state, legal,
                    hand=env.hands[player],
                    top_card=env.discard_pile[-1]
                )

            next_state, reward, done, info = env.step(action)

            # Only store transitions for our DQN agent (player 0)
            if player == 0:
                agent.buffer.push(state, action, reward, next_state, done)
                agent.train_step()

            state = next_state
            total_reward += reward if player == 0 else 0
            steps += 1

        # Track win
        if info.get('winner') == 0:
            episode_wins += 1

        # Track cards remaining (secondary metric)
        cards_left = len(env.hands[1]) if info.get('winner') == 0 \
            else len(env.hands[0])
        episode_cards_left.append(cards_left)

        # Update target network
        if ep % TARGET_UPDATE == 0:
            agent.update_target()

        # Log every 100 episodes
        if (ep + 1) % LOG_INTERVAL == 0:
            win_rate = episode_wins / LOG_INTERVAL
            avg_cards = np.mean(episode_cards_left)
            win_history.append(win_rate)
            avg_cards_history.append(avg_cards)
            print(f"Episode {ep+1:>6} | Win rate: {win_rate:.2f} "
                  f"| Avg cards remaining: {avg_cards:.1f} "
                  f"| Buffer: {len(agent.buffer)}")
            episode_wins = 0
            episode_cards_left = []

    agent.save('dqn_model.pt')
    print("\nTraining complete. Model saved.")
    return agent, win_history, avg_cards_history


def evaluate(agent, n_games=500):
    """
    Evaluate the trained DQN agent against random and heuristic baselines.
    Returns win counts for each matchup.
    """
    env = CardGameEnv(num_players=2)
    random_agent = RandomAgent()
    heuristic_agent = HeuristicAgent()

    dqn_vs_random = 0
    dqn_vs_heuristic = 0
    random_wins = 0
    heuristic_wins = 0

    print(f"\nEvaluating over {n_games} games each...\n")

    for _ in range(n_games):
        winner = run_game(env, agent, random_agent)
        if winner == 0:
            dqn_vs_random += 1
        else:
            random_wins += 1

    for _ in range(n_games):
        winner = run_game(env, agent, heuristic_agent)
        if winner == 0:
            dqn_vs_heuristic += 1
        else:
            heuristic_wins += 1

    print(f"DQN vs Random:    DQN wins {dqn_vs_random}/{n_games} "
          f"({dqn_vs_random/n_games:.1%})")
    print(f"DQN vs Heuristic: DQN wins {dqn_vs_heuristic}/{n_games} "
          f"({dqn_vs_heuristic/n_games:.1%})")

    return {
        'dqn_vs_random': dqn_vs_random / n_games,
        'dqn_vs_heuristic': dqn_vs_heuristic / n_games,
        'random_win_rate': random_wins / n_games,
        'heuristic_win_rate': heuristic_wins / n_games
    }


if __name__ == '__main__':
    agent, win_history, avg_cards_history = train()
    results = evaluate(agent)