import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from HeatMapEncDecCNN import HeatmapCNN
from SoccerBallHeatmapDataset import SoccerBallHeatmapDataset
from Utility import calculate_iou, heatmap_to_bbox, evaluate_model, visualize_predictions


def train_model(model, train_loader, val_loader, optimizer, scheduler, device, num_epochs):

    # mean criterion loss chosen as Mean square error loss 
    criterion = nn.MSELoss()
    
    #stroing the train and validation metrics
    train_losses = []
    train_ious = []
    val_losses = []
    val_ious = []
    best_iou = 0.0
    best_epoch = 0
    # early stopping parameters patience is set to 50 epochs
    patience = 50
    patience_counter = 0
    

    #modelts training loop
    for epoch in range(num_epochs):
        # Training the model in the training mode 
        model.train()

        #tracking per epochs metrics
        epoch_loss = 0.0
        train_total_iou = 0.0
        train_num_samples = 0

        
        for images, heatmaps, true_bboxes in train_loader:
            #move data to gpu if available else cpu
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            true_bboxes = true_bboxes.to(device)
            
            # zero the parameter gradients from the previous step
            optimizer.zero_grad()
            # forward pass to predict the heatmap from the input images
            pred_heatmaps = model(images)
            # calculate the loss between predicted heatmap and ground truth heatmap
            loss = criterion(pred_heatmaps, heatmaps)
            # backpropagation to compute gradients
            loss.backward()
            # optimizer step to update model weights
            optimizer.step()
            
            # accumulate the loss for epoch average
            epoch_loss += loss.item()
            
            # Calculate iou for the batch between predicted and true bounding boxes
            with torch.no_grad():
                #convert predicted heatmaps to bounding boxes
                pred_bboxes = heatmap_to_bbox(pred_heatmaps).to(device)
                #calculate the iou for for all predictions in the batch
                iou = calculate_iou(pred_bboxes, true_bboxes)
                #sum all the iou in the batches for mean computation later
                train_total_iou += iou.sum().item()
                train_num_samples += images.size(0)
        
        # Calculate average loss and mean iou for the epoch while training
        avg_train_loss = epoch_loss / len(train_loader)
        mean_train_iou = train_total_iou / train_num_samples
        train_losses.append(avg_train_loss)
        train_ious.append(mean_train_iou)
        
        # Validation phase
        # .eval sets to evaluation mode and no gradients are calculated
        model.eval()
        #keeping the validation metrics
        val_loss = 0.0
        total_iou = 0.0
        num_samples = 0
        
        #disabling graditent for faster validateion
        with torch.no_grad():
            #move data to gpu if available else cpu
            for images, heatmaps, true_bboxes in val_loader:
                images = images.to(device)
                heatmaps = heatmaps.to(device)
                true_bboxes = true_bboxes.to(device)
                
                #only forward pass to get the predicted heatmaps (no backpropagation required all it will update weight in evaluation)
                pred_heatmaps = model(images)

                #validation loss mse between the predicted heatmap and ground truth heatmap
                loss = criterion(pred_heatmaps, heatmaps)
                val_loss += loss.item()
                
                # Convert heatmap to bbox for IoU calculation for validation predictions
                pred_bboxes = heatmap_to_bbox(pred_heatmaps).to(device)
                iou = calculate_iou(pred_bboxes, true_bboxes)
                total_iou += iou.sum().item()
                num_samples += images.size(0)
        
        # Calculate average loss and mean iou for the epoch while validating
        avg_val_loss = val_loss / len(val_loader)
        mean_iou = total_iou / num_samples
        
        val_losses.append(avg_val_loss)
        val_ious.append(mean_iou)
        
        #update the learning rate based on validation iou if it does not improve for 15 epochs
        scheduler.step(mean_iou)
        
        #saving the best model checkpoint based on best iou on validation set
        if mean_iou > best_iou:
            best_iou = mean_iou
            best_epoch = epoch + 1
            #patience counter reset if we get a new best iou
            patience_counter = 0
            # Save complete checkpoint with all metrics
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_losses': train_losses,
                'train_ious': train_ious,
                'val_losses': val_losses,
                'val_ious': val_ious,
                'best_iou': best_iou,
                'best_epoch': best_epoch
            }
            torch.save(checkpoint, 'soccer_ball_detector_heatmap.pth')
        else:
            #incrementing the patience counter if no improvement in iou
            patience_counter += 1
        progress_ckpt = {
        'epoch': epoch + 1,
        'train_losses': train_losses,
        'train_ious': train_ious,
        'val_losses': val_losses,
        'val_ious': val_ious,
        'best_iou': best_iou,
        'best_epoch': best_epoch
        }
        torch.save(progress_ckpt, 'training_progress.pth')
        
        #for display purposes getting the current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        #printing the metrics after every epoch for better understanding of the performance
        print(f'Epoch [{epoch+1}/{num_epochs}] | '
              f'Train Loss: {avg_train_loss:.6f} | Train IoU: {mean_train_iou:.4f} ({mean_train_iou*100:.2f}%) | '
              f'Val Loss: {avg_val_loss:.6f} | Val IoU: {mean_iou:.4f} ({mean_iou*100:.2f}%) | '
              f'LR: {current_lr:.6f}')
        
        # early stopping if no improvement is found for the patience we are setting            
        if patience_counter >= patience:
            print(f'\nEarly stopping at epoch {epoch+1} (no improvement for {patience} epochs)')
            break
    
    print(f'\nBest IoU: {best_iou:.4f} at epoch {best_epoch}')
    return train_losses, train_ious, val_losses, val_ious



def main():
    # select device gpu if not available train on cpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"using device: {device}")

    # Data augmentation and normalization for training
    # transforming to tensors and normalizing betwen -1 and 1 so the mean is 0.5 for all and standard deviation is 0.5
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    #cropping the image to 512x512 around the ball based on the bounding box in the csv file making it 
    # fixed square size and this would be the modiel input size    
    crop_size = 512
    
    #creating train, validation and test datasets using our custom soccerballheatmapdataset class
    train_dataset = SoccerBallHeatmapDataset('./Soccerball/train', crop_size=crop_size, 
                                             transform=transform, augment=True)
    val_dataset = SoccerBallHeatmapDataset('./Soccerball/valid', crop_size=crop_size,
                                           transform=transform, augment=False)
    test_dataset = SoccerBallHeatmapDataset('./Soccerball/test', crop_size=crop_size,
                                            transform=transform, augment=False)

    #creating dataloaders for train, validation and test datasets and we feed dataset in a batch of 8,
    # we could use 16 or 32 if we had more memory but i am training on laptop so 8 is good enough
    #shuffling the training data so that model does not learn any order in the data
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    #initializing the model and moving it to our device that would be cuda(gpu) if available else cpu
    model = HeatmapCNN().to(device)
    # print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # the optimizer used is Adam and we use a learning rate scheduler that reduces the learning rate by half if
    # the validation IoU does not improve for 15 epochs this helps in fine tuning the model
    # and avoiding overfitting but the patience can be changed for now it is 15 for lr scheduler
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=15, verbose=True, min_lr=1e-6
    )
    
    print(f"\nheatmap based detection:")
    print("- Network learns to predict WHERE ball is (heatmap)")
    print("- Bbox calculated from heatmap peak")
    
    # we start the training process for number of epochs we want
    # i have set it to 200 epochs for now as the model stops training after some epochs because of early stopping
    # and patience set for early stopping
    train_losses, train_ious, val_losses, val_ious = train_model(
        model, train_loader, val_loader, optimizer, scheduler, device, num_epochs=200
    )


    #loading the best saved model checkpoint for final evaluation on test set    
    checkpoint = torch.load('soccer_ball_detector_heatmap.pth', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\nFinal test evaluation...")
    mean_iou, accuracy = evaluate_model(model, test_loader, device)
    print(f"\n{'='*50}")
    print(f"final_result:")
    print(f"{'='*50}")
    print(f"Mean IoU: {mean_iou:.4f} ({mean_iou*100:.2f}%)")
    print(f"Accuracy : {accuracy:.2f}%")
    
    # i try to visualize 5 samples from the test set and save the images with accuracy(iou) and the corresponding heatmaps   
    visualize_predictions(model, test_dataset, device, num_samples=5)
    torch.save(model.state_dict(), 'soccer_ball_detector_heatmap.pth')
    print("Model saved as 'soccer_ball_detector_heatmap.pth'")

if __name__ == "__main__":
    main()