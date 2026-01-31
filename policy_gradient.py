import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyGradientFF(torch.nn.Module):
    def __init__(
        self, n_features, n_actions, neurons, activation_function, learning_rate
    ):
        super().__init__()
        self.n_features = n_features
        self.neurons = neurons
        self.activation_function = activation_function
        self.learning_rate = learning_rate
        self.output_activation = F.softmax

        self.n_layers = len(self.neurons) + 1
        self.layers = torch.nn.ModuleList()
        for index in range(self.n_layers):
            if index == 0:
                in_dim = n_features
                out_dim = neurons[index]
            elif index == self.n_layers - 1:
                in_dim = neurons[index - 1]
                out_dim = n_actions
            else:
                in_dim = neurons[index - 1]
                out_dim = neurons[index]
            self.layers.append(nn.Linear(in_dim, out_dim))

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.n_actions = n_actions

    def forward(self, current_layer):
        current_layer = current_layer.float()
        for index, layer in enumerate(self.layers):
            if index < self.n_layers - 1:
                current_layer = self.activation_function(layer(current_layer))
            else:
                current_layer = self.output_activation(layer(current_layer), dim=1)
        return current_layer

    def get_loss(self, states, actions, rewards):
        states = torch.tensor(states).float()
        actions = torch.tensor(actions)
        rewards = torch.tensor(rewards).float()

        policy = self.forward(states)
        actions_one_hot = F.one_hot(actions.to(torch.int64), num_classes=self.n_actions)
        action_probabilities = torch.sum(policy * actions_one_hot, dim=1)
        return -torch.mean(rewards * torch.log(action_probabilities + 0.001))

    def custom_train(self, states, actions, rewards, epochs, verbose=False):
        """Training loop for the policy gradient model"""
        for i in range(epochs):
            self.optimizer.zero_grad()
            loss = self.get_loss(states, actions, rewards)
            loss.backward()
            self.optimizer.step()
