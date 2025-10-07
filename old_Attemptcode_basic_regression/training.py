import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from CustomCNN import CustomCNN
from SoccerBallDataset import SoccerBallDataset
import torch.optim as optim
from tqdm import tqdm
from Utility import iou_loss, calculate_IoU_metric
import matplotlib.pyplot as plt


def train_epoch(model, dataloader, optimizer, criterion, device):
    # training for one epoch, it will be called num of epochs time
    model.train()
    total_loss = 0
    total_iou = 0

    for images, targets in tqdm(dataloader, desc="Training"):
        images = images.to(device)
        targets = targets.to(device)

        # forward pass
        predictions = model(images)
        loss = 0.5 * criterion(predictions, targets) + 0.5 * iou_loss(predictions, targets)

        # calculate iou
        iou = calculate_IoU_metric(predictions, targets)
        total_iou += iou.mean().item()

        # backpass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(dataloader)
    average_iou = total_iou / len(dataloader)

    return average_loss, average_iou


def validate(model, dataloader, criterion, device):
    # validating for one epoch, it will be called num of epochs time

    model.eval()
    total_loss = 0
    total_iou = 0

    # same as training for one epoch but the only change would be to do no grad as for validating i dont want the
    # gradient descent computation and thus no backpass or step
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            targets = targets.to(device)

            # forward pass
            predictions = model(images)
            loss = criterion(predictions, targets)

            # calculate iou
            iou = calculate_IoU_metric(predictions, targets)
            total_iou += iou.mean().item()
            total_loss += loss.item()

    average_loss = total_loss / len(dataloader)
    average_iou = total_iou / len(dataloader)

    return average_loss, average_iou


def main():
    # hyper params
    BATCH_SIZE = 4
    LEARINING_RATE = 0.001
    NUM_EPOCHS = 20

    # we need to create the dataset first
    print("------------------loading dataset------------------")
    train_dataset = SoccerBallDataset('./Soccerball/train')
    val_dataset = SoccerBallDataset('./Soccerball/valid')
    test_dataset = SoccerBallDataset('./Soccerball/test')

    # create the dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("\n------------------loading dataset done------------------")

    # inintializing the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nInitializing model on {device}...")
    model = CustomCNN().to(device)

    # we need a loss function for training which is MSE for now
    criterion = nn.MSELoss()

    # we need to define the optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARINING_RATE)

    # start of the training loop
    print("\ntraining starting")

    # empty list to keep the losess after every epoch
    train_losses = []
    val_losses = []
    train_ious = []
    val_ious = []

    # keep the best iou
    best_val_iou = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")

        # train the model and keep the train losses and ious
        train_loss, train_iou = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)
        train_ious.append(train_iou)

        # validate the model and keep the val losses and ious
        val_loss, val_iou = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_ious.append(val_iou)

        print(f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        # saving teh best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), 'best_model.pth')
            print("best model has been saved!")

    # testing the model on the test loader
    print("\n------------------Testing------------------")
    model.load_state_dict(torch.load('best_model.pth'))
    #we can utilize the validate function for testing
    test_loss, test_iou = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test IoU: {test_iou:.4f}")
    print(f"Test Accuracy (IoU>0.5): {(test_iou > 0.5) * 100:.2f}%")

    # Plot training curves
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')

    plt.subplot(1, 2, 2)
    plt.plot(train_ious, label='Train IoU')
    plt.plot(val_ious, label='Val IoU')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.legend()
    plt.title('Training and Validation IoU')

    plt.tight_layout()
    plt.savefig('training_curves.png')
    return model


if __name__ == "__main__":
    model = main()
    print("\nTraining complete!")