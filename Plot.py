import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curve(win_history):
    """
    Plot 1: DQN win rate over training episodes.
    x-axis = episodes, y-axis = win rate per 100-game batch.
    """
    episodes = [(i + 1) * 100 for i in range(len(win_history))]
    plt.figure(figsize=(9, 4))
    plt.plot(episodes, win_history, label='DQN agent',
             color='steelblue', lw=2)
    plt.axhline(0.5, color='gray', linestyle='--',
                alpha=0.7, label='Random baseline (50%)')
    # Smoothed trend line
    if len(win_history) > 5:
        smoothed = np.convolve(win_history,
                               np.ones(5) / 5, mode='valid')
        smooth_ep = episodes[4:]
        plt.plot(smooth_ep, smoothed, color='navy',
                 lw=1.5, linestyle='--', label='Smoothed (5-ep avg)')
    plt.xlabel('Training episodes')
    plt.ylabel('Win rate (per 100 games)')
    plt.title('Learning curve: DQN win rate over time')
    plt.legend()
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=150)
    plt.show()
    print("Saved: learning_curve.png")


def plot_comparison(results):
    """
    Plot 2: Bar chart comparing DQN, random, and heuristic win rates.
    """
    agents = ['DQN\nvs Random', 'Random\nvs DQN',
              'DQN\nvs Heuristic', 'Heuristic\nvs DQN']
    rates = [
        results['dqn_vs_random'],
        results['random_win_rate'],
        results['dqn_vs_heuristic'],
        results['heuristic_win_rate']
    ]
    colors = ['steelblue', 'salmon', 'steelblue', 'mediumseagreen']

    plt.figure(figsize=(8, 4))
    bars = plt.bar(agents, rates, color=colors, width=0.5)
    plt.ylabel('Win rate')
    plt.ylim(0, 1)
    plt.title('Final performance comparison')
    plt.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    for bar, rate in zip(bars, rates):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.02,
                 f'{rate:.1%}', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig('comparison.png', dpi=150)
    plt.show()
    print("Saved: comparison.png")


def plot_hand_size(avg_cards_history):
    """
    Plot 3: Average cards remaining in the losing player's hand.
    A downward trend shows the agent is winning faster / more decisively.
    """
    episodes = [(i + 1) * 100 for i in range(len(avg_cards_history))]
    plt.figure(figsize=(9, 4))
    plt.plot(episodes, avg_cards_history,
             color='coral', lw=2, label='Avg cards remaining')
    plt.xlabel('Training episodes')
    plt.ylabel('Avg cards remaining at game end')
    plt.title('Secondary metric: hand size at game end (lower = agent winning faster)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('hand_size.png', dpi=150)
    plt.show()
    print("Saved: hand_size.png")


def plot_loss(loss_history, smoothing=200):
    """
    Plot 4 (optional): Training loss over steps.
    """
    plt.figure(figsize=(9, 4))
    plt.plot(loss_history, alpha=0.3, color='gray', label='Raw loss')
    if len(loss_history) > smoothing:
        smoothed = np.convolve(loss_history,
                               np.ones(smoothing) / smoothing, mode='valid')
        plt.plot(smoothed, color='steelblue', lw=2, label='Smoothed')
    plt.xlabel('Training steps')
    plt.ylabel('MSE loss')
    plt.title('DQN training loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_loss.png', dpi=150)
    plt.show()
    print("Saved: training_loss.png")