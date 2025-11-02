import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # Первый сверточный слой: вход 3 канала (RGB), выход 6 карт признаков, ядро 5x5
        self.conv1 = nn.Conv2d(3, 6, 5)
        # MaxPooling слой 2x2
        self.pool = nn.MaxPool2d(2, 2)
        # Второй сверточный слой: вход 6, выход 16
        self.conv2 = nn.Conv2d(6, 16, 5)
        # Полносвязные слои
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        # Прямое распространение
        x = self.pool(F.relu(self.conv1(x)))  # conv1 -> relu -> pool
        x = self.pool(F.relu(self.conv2(x)))  # conv2 -> relu -> pool
        x = x.view(-1, 16 * 5 * 5)            # выравниваем тензор
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)                       # выход без softmax (для CrossEntropyLoss)
        return x