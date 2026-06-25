import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class SimpleModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def train_model(model, criterion, optimizer, x_train, y_train, epochs=100):
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(x_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

def evaluate_model(model, x_test):
    model.eval()
    with torch.no_grad():
        predictions = model(x_test)
    return predictions

if __name__ == '__main__':
    # Dummy data
    np.random.seed(42)
    torch.manual_seed(42)
    
    x_train = np.random.rand(100, 3).astype(np.float32)
    y_train = np.random.rand(100, 1).astype(np.float32)
    x_test = np.random.rand(10, 3).astype(np.float32)

    x_train_tensor = torch.tensor(x_train)
    y_train_tensor = torch.tensor(y_train)
    x_test_tensor = torch.tensor(x_test)

    # Model parameters
    input_dim = 3
    hidden_dim = 5
    output_dim = 1

    # Initialize model, loss, and optimizer
    model = SimpleModel(input_dim, hidden_dim, output_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Train the model
    train_model(model, criterion, optimizer, x_train_tensor, y_train_tensor, epochs=200)

    # Evaluate the model
    predictions = evaluate_model(model, x_test_tensor)
    print("Predictions on test data:")
    print(predictions)