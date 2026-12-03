import torch
import torch.nn as nn
import torch.nn.functional as F

class ActorSoftmax(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, num_hidden_layers=2):
        super(ActorSoftmax, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.extra = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden_layers - 2)]) # from config
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        for layer in self.extra:   
            x = F.relu(layer(x))   
        probs = F.softmax(self.fc3(x), dim=1)
        return probs

class Critic(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, num_hidden_layers=2):   # changed
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.extra = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden_layers - 2)])
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        for layer in self.extra:
            x = F.relu(layer(x))
        value = self.fc3(x)
        return value