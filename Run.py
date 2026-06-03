from Train import train, evaluate
from Plot import (plot_learning_curve, plot_comparison,
                  plot_hand_size, plot_loss)

if __name__ == '__main__':
    # Step 1: Train
    agent, win_history, avg_cards_history = train()

    # Step 2: Evaluate against baselines
    results = evaluate(agent, n_games=500)

    # Step 3: Plot all graphs
    plot_learning_curve(win_history)
    plot_comparison(results)
    plot_hand_size(avg_cards_history)
    plot_loss(agent.loss_history)

    print("\nAll done. Check learning_curve.png, comparison.png, "
          "hand_size.png, training_loss.png")