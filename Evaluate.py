from env import CardGameEnv
from Agent import DQNAgent
from Train import evaluate
from Plot import plot_comparison

# Load the already-trained model
env = CardGameEnv(num_players=2)
state_dim = env.reset().shape[0]
action_dim = 55

agent = DQNAgent(state_dim, action_dim)
agent.load('dqn_model.pt')

# Fix: patch select_action to accept and ignore extra kwargs
original_select = agent.select_action
agent.select_action = lambda state, legal, **kwargs: original_select(state, legal)

# Evaluate and plot
results = evaluate(agent, n_games=500)
plot_comparison(results)