import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

class LeNet5(nn.Module):
    def __init__(self, variant='regular', input_shape=(1, 28, 28)):
        super(LeNet5, self).__init__()
        self.variant = variant

        # Regular implementation of Lenet-5 architecture
        # C1: Convolutional Layer
        self.c1_layer = nn.Conv2d(1, 6, kernel_size=5)
        # S2: Subsampling Layer (Average Pooling)
        self.s2_layer = nn.AvgPool2d(kernel_size=2, stride=2)
        # C3: Convolutional Layer
        self.c3_layer = nn.Conv2d(6, 16, kernel_size=5)
        # S4: Subsampling Layer (Average Pooling)
        self.s4_layer = nn.AvgPool2d(kernel_size=2, stride=2)
        # C5: Convolutional Layer
        self.c5_layer = nn.Conv2d(16, 120, kernel_size=5)

        # F6: Fully Connected Layer
        self.f6_layer = nn.Linear(120, 84)
        # Output Layer
        self.output_layer = nn.Linear(84, 10) #Using Linear activation for output layer since CrossEntropyLoss combines LogSoftmax and NLLLoss

    def forward(self, x):
        #Forward pass for regular convolutional layers
        x = F.relu(self.c1_layer(x))
        x = self.s2_layer(x)
        x = F.relu(self.c3_layer(x)) #Using relu after convolutional layer to introduce non-linearity, which is common in CNN implementations.
        x = self.s4_layer(x)
        x = F.relu(self.c5_layer(x))
        x = x.view(-1, 120)
        x = F.relu(self.f6_layer(x))
        x = self.output_layer(x)
        return x

    def load_data(self, batch_size=64):
        # Load and transform MNIST dataset
        transform = transforms.Compose([
            transforms.Resize((32, 32)), #Resizing because the Lenet-5 takes 32*32 takes as input.
            transforms.ToTensor(),
        ])
        train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
        return train_loader, test_loader, test_dataset

    def train_model(self, epochs=20, lr=0.001, batch_size=64):
        # Train the model and return loss and accuracy history (Standard function)
        train_loader, test_loader, test_dataset = self.load_data(batch_size)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)

        loss_history = []
        accuracy_history = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0

            for images, labels in train_loader:
                optimizer.zero_grad() #Clearing the gradients of all optimized tensors before the backward pass, which is necessary to prevent accumulation of gradients from multiple backward passes
                outputs = self(images)
                loss = criterion(outputs, labels)
                loss.backward() #Computing the gradient of the loss with respect to the model parameters. This is necessary for updating the parameters in the optimization step.
                optimizer.step() #Performing a single optimization step (parameter update) based on the current gradients. This is where the model learns by adjusting its parameters to minimize the loss.
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            loss_history.append(avg_loss)

            # Evaluate on test set
            self.eval()
            correct = 0
            with torch.no_grad(): #Disabling gradient calculation for evaluation to save memory and computations, since we don't need gradients during evaluation.
                for images, labels in test_loader:
                    outputs = self(images)
                    pred = outputs.argmax(dim=1)
                    correct += pred.eq(labels).sum().item()

            acc = correct / len(test_dataset)
            accuracy_history.append(acc)

            print(f"Epoch {epoch+1}/{epochs}: Loss {avg_loss:.4f}, Accuracy {acc:.4f}")

        return loss_history, accuracy_history

    @staticmethod
    def plot_history(loss_history, accuracy_history, title_prefix="LeNet-5"):
        # Plot training loss and accuracy curves (black and white, latex suitable)
        epochs = len(loss_history)
        plt.figure(figsize=(12, 4))

        # Loss plot (black and white, pattern)
        plt.subplot(1, 2, 1)
        plt.plot(range(1, epochs+1), loss_history, color='black', linestyle='-', linewidth=2, marker='o', markerfacecolor='white')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title(f'{title_prefix} - Loss vs Epochs')
        plt.grid(True, color='gray', linestyle='--', linewidth=0.5)

        # Accuracy plot (black and white, pattern)
        plt.subplot(1, 2, 2)
        plt.plot(range(1, epochs+1), accuracy_history, color='black', linestyle='--', linewidth=2, marker='s', markerfacecolor='white')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.title(f'{title_prefix} - Accuracy vs Epochs')
        plt.grid(True, color='gray', linestyle='--', linewidth=0.5)

        plt.tight_layout()
        return plt

if __name__ == "__main__":
    model_regular = LeNet5(variant='regular')
    loss_regular, accuracy_regular = model_regular.train_model(epochs=10, lr=0.001, batch_size=128) #10 epochs is enough since the convergence is faster for MNIST dataset and we want to save time during training. We can increase the epochs if we want to see more detailed convergence behavior.
    plt_regular = LeNet5.plot_history(loss_regular, accuracy_regular, "Regular LeNet-5")
    plt_regular.savefig('regular_lenet5_plots_bw.png')
    plt_regular.show()

