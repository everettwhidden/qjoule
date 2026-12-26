import torch
from data import get_data

train_data, test_data = get_data()


torch.manual_seed(0)

class MLP(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.flatten = torch.nn.Flatten()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.relu = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    image, label = train_data[0]

    model = MLP(784, 64, 10)
    out = model(image)

    print(out)
    print(out.shape)
    print(label)

    print(torch.argmax(out, dim = 1))

class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.flatten = torch.nn.Flatten()
        self.conv1 = torch.nn.Conv2d(1, 8, 3)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv2d(8, 16, 3)
        self.pool = torch.nn.MaxPool2d(2)
        self.fc = torch.nn.Linear(400, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x