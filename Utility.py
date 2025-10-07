import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from torchvision import transforms


def generate_gaussian_heatmap(center_x, center_y, height, width, sigma=5):
    """
    gaussian heatmap generation
    ball location peak 1 and rest 0
    2 dimensional array so 2 dim gaussian formula used
    """
    #creating x,y coodinates grid for each pixel in the image
    x = np.arange(0, width, 1, float)
    y = np.arange(0, height, 1, float)
    #resahping the the y to be a column vector
    y = y[:, np.newaxis]
    
    # 2 dimensional gaussian formula
    # exp(-((x - center_x)^2 + (y - center_y)^2) / (2 * sigma^2))
    #sigma is the one that controls how wide the the glow is around the ball center
    heatmap = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (2 * sigma**2))
    return heatmap




def heatmap_to_bbox(heatmap, crop_size=512, ball_radius=15):
    """
    Convert heatmap prediction to bounding box [xmin, ymin, xmax, ymax]
    finding out the max activation that is the predicted ball center and create a small box around it
    """
    batch_size = heatmap.shape[0]
    bboxes = []
    
    for i in range(batch_size):
        #extract one heatmap from the batch and remove the channel dimension by using 0
        h = heatmap[i, 0].cpu().numpy()
        
        # find the index of max intesity 1 or closer to 1
        peak_idx = np.argmax(h)
        #convert flattented index back to 2d cooridantes
        peak_y = peak_idx // crop_size
        peak_x = peak_idx % crop_size
        
        # Create bbox around peak which is the center and normalize between 0-1 based on crop size
        xmin = max(0, (peak_x - ball_radius) / crop_size)
        ymin = max(0, (peak_y - ball_radius) / crop_size)
        xmax = min(1, (peak_x + ball_radius) / crop_size)
        ymax = min(1, (peak_y + ball_radius) / crop_size)
        
        bboxes.append([xmin, ymin, xmax, ymax])
    
    #we will return all the bounding boxes as a tensor
    return torch.tensor(bboxes, dtype=torch.float32)



def calculate_iou(pred_box, true_box):
    '''
    computes iou between predicted and true bounding boxes
    both pred_box and true_box are tensors of shape (N, 4) where N is the number of boxes
    and each box is represented as [xmin, ymin, xmax, ymax]
    iou=area of overlap/area of union
    '''

    #get teh inteersection coordinates
    x1_inter = torch.max(pred_box[:, 0], true_box[:, 0])
    y1_inter = torch.max(pred_box[:, 1], true_box[:, 1])
    x2_inter = torch.min(pred_box[:, 2], true_box[:, 2])
    y2_inter = torch.min(pred_box[:, 3], true_box[:, 3])
    
    #compute the area of intersection, pred box and true box
    inter_area = torch.clamp(x2_inter - x1_inter, min=0) * torch.clamp(y2_inter - y1_inter, min=0)
    
    # compute the area of the predicted and true boxes
    pred_area = (pred_box[:, 2] - pred_box[:, 0]) * (pred_box[:, 3] - pred_box[:, 1])
    true_area = (true_box[:, 2] - true_box[:, 0]) * (true_box[:, 3] - true_box[:, 1])
    # compute the area of union
    union_area = pred_area + true_area - inter_area
    
    # compute the iou dividing it with a small value to avoid division by zero
    iou = inter_area / (union_area + 1e-6)
    return iou




def evaluate_model(model, test_loader, device):
    '''
    Evaluate the model on the test dataset and compute mean IoU and accuracy
    accuracy is defined as the percentage of samples with IoU > 0.5
    '''
    #set the model to evaluation mode
    model.eval()
    total_iou = 0.0
    num_samples = 0
    ious = []
    
    with torch.no_grad():
        #iterate over the test data loader
        for images, _, true_bboxes in test_loader:
            #move it to gpu if possible
            images = images.to(device)
            true_bboxes = true_bboxes.to(device)
            
            #predict the heatmaps 
            pred_heatmaps = model(images)
            #convert heatmaps to bounding boxes
            pred_bboxes = heatmap_to_bbox(pred_heatmaps).to(device)
            
            #calculate the iou for each sample in the batch
            iou = calculate_iou(pred_bboxes, true_bboxes)

            #accumulate the iou and number of samples
            ious.extend(iou.cpu().numpy().tolist())
            total_iou += iou.sum().item()
            num_samples += images.size(0)
    
    #calculate mean iou and accuracy
    mean_iou = total_iou / num_samples
    good_detections = sum([1 for iou in ious if iou > 0.5])
    accuracy = (good_detections / num_samples) * 100
    
    return mean_iou, accuracy



def visualize_predictions(model, dataset, device, num_samples=5):
    '''
    show predicted boxes vs true boxes on sample images from the dataset 
    and also show the predicted heatmaps
    and save the figure as 'Prediction_soccerball.png'
    '''
    model.eval()
    #top row boxed images and bottom row heatmaps
    fig, axes = plt.subplots(2, num_samples, figsize=(20, 8))
    

    for i in range(num_samples):
        #get a single image from the dataset
        image, true_heatmap, true_bbox = dataset[i]
        
        with torch.no_grad():
            #run forward pass to get the predicted heatmap and bounding box
            image_input = image.unsqueeze(0).to(device)
            pred_heatmap = model(image_input).cpu().squeeze()
            pred_bbox = heatmap_to_bbox(pred_heatmap.unsqueeze(0).unsqueeze(0)).squeeze()
        
        #convert image tensor to numpy for displaying from -1,1 to 0,1
        img_display = image.permute(1, 2, 0).numpy()
        img_display = (img_display * 0.5) + 0.5
        
        h, w = img_display.shape[:2]
        
        #scale the boxes back to original image size coordinates
        true_box = [true_bbox[0].item()*w, true_bbox[1].item()*h, 
                   true_bbox[2].item()*w, true_bbox[3].item()*h]
        pred_box = [pred_bbox[0].item()*w, pred_bbox[1].item()*h, 
                   pred_bbox[2].item()*w, pred_bbox[3].item()*h]
        
        #calculate iou for display
        iou = calculate_iou(pred_bbox.unsqueeze(0), true_bbox.unsqueeze(0)).item()
        
        axes[0, i].imshow(img_display)
        
        #predict box in red and true box in green
        rect_true = patches.Rectangle(
            (true_box[0], true_box[1]),
            true_box[2] - true_box[0],
            true_box[3] - true_box[1],
            linewidth=2, edgecolor='g', facecolor='none', label='True'
        )
        axes[0, i].add_patch(rect_true)
        
        rect_pred = patches.Rectangle(
            (pred_box[0], pred_box[1]),
            pred_box[2] - pred_box[0],
            pred_box[3] - pred_box[1],
            linewidth=2, edgecolor='r', facecolor='none', label='Pred'
        )
        axes[0, i].add_patch(rect_pred)
        
        #display iou on the image
        axes[0, i].set_title(f'IoU: {iou:.3f}')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].legend()
        
        #bottom row is the generated heatmaps
        axes[1, i].imshow(pred_heatmap.numpy(), cmap='hot')
        axes[1, i].set_title('Predicted Heatmap')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    #save the figure
    plt.savefig('Prediction_soccerball.png', dpi=150, bbox_inches='tight')
    print("Saved predictions to 'Prediction_soccerball.png'")



def plot_training_curves(model_checkpoint_path):
    '''
    plotting the training and validation loss and iou curves

    '''
    #load check point
    checkpoint = torch.load(model_checkpoint_path, map_location='cpu')
    #save it into variables
    train_losses = checkpoint.get('train_losses', [])
    val_losses = checkpoint.get('val_losses', [])
    train_ious = checkpoint.get('train_ious', [])
    val_ious = checkpoint.get('val_ious', [])
    best_iou = checkpoint.get('best_iou', 0.0)
    best_epoch = checkpoint.get('best_epoch', 0)

    epochs = range(1, len(train_losses) + 1)

    #plotting the loss curve
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=4)
    plt.plot(epochs, val_losses, 'r-o', label='Validation Loss', linewidth=2, markersize=4)
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True,linestyle='--', alpha=0.6)

    #plot the iou accuracy graph
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_ious, 'b-o', label='Training IoU', linewidth=2, markersize=4)
    plt.plot(epochs, val_ious, 'r-o', label='Validation IoU', linewidth=2, markersize=4)
    plt.axvline(x=best_epoch, color='g', linestyle='--', label=f'Best Val IoU: {best_iou:.3f} at Epoch {best_epoch}')
    plt.xlabel('Epochs')
    plt.ylabel('mean IoU')
    plt.title('Training and Validation IoU')
    plt.legend()
    plt.grid(True,linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig('trainingLoss_accuracy_curves.png', dpi=150, bbox_inches='tight')

    print("graph plotted and saved as 'trainingLoss_accuracy_curves.png'")



def predict_single_image(model, image_path, device='cuda', crop_size=512, save_path='single_image_prediction.png', true_bbox=None):
    '''
    predict the bbox and draw the box in the image
    '''
    
    model.eval()

    #load the image
    img = Image.open(image_path).convert('RGB')

    #match the training transform
    transform = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    img_tensor = transform(img).unsqueeze(0).to(device)

    #forward pass
    with torch.no_grad():
        pred_heatmap = model(img_tensor).cpu()

    pred_bbox = heatmap_to_bbox(pred_heatmap).squeeze()

    #draw the box on the original image
    img_display = np.array(img.resize((crop_size, crop_size))) / 255.0
    h,w = img_display.shape[:2]

    #scale box
    pxmin = pred_bbox[0].item() * w
    pymin = pred_bbox[1].item() * h
    pxmax = pred_bbox[2].item() * w
    pymax = pred_bbox[3].item() * h

    fig,ax = plt.subplots(1,1, figsize=(6,6))
    ax.imshow(img_display)

    #draw predicted box in red
    rect = patches.Rectangle(
        (pxmin, pymin),
        pxmax - pxmin,
        pymax - pymin,
        linewidth=2, edgecolor='r', facecolor='none', label='Predicted Box'
    )
    ax.add_patch(rect)

    #if true box is provided draw it in green
    if true_bbox is not None:
        # Normalize both boxes to compute IoU
        true_bbox_tensor = torch.tensor([
            true_bbox[0] / w, true_bbox[1] / h,
            true_bbox[2] / w, true_bbox[3] / h
        ]).unsqueeze(0)

        pred_bbox_tensor = pred_bbox.unsqueeze(0)
        iou = calculate_iou(pred_bbox_tensor, true_bbox_tensor).item()

        # Draw true box
        rect_true = patches.Rectangle(
            (true_bbox[0], true_bbox[1]),
            true_bbox[2] - true_bbox[0],
            true_bbox[3] - true_bbox[1],
            linewidth=2, edgecolor='g', facecolor='none',
            label='True Box'
        )
        ax.add_patch(rect_true)
        ax.set_title(f"IoU: {iou:.3f}", fontsize=12)
    else:
        iou = None
        ax.set_title("Prediction Only", fontsize=12)


    #display the coordinates on the box
    coord_text = f"Pred BBox: [xmin={pxmin:.1f}, ymin={pymin:.1f}, xmax={pxmax:.1f}, ymax={pymax:.1f}]"
    ax.text(0.02, -0.08, coord_text, fontsize=10, color='white', backgroundcolor='black',
            transform=ax.transAxes, va='top', wrap=True)
    ax.legend()
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved prediction image with bounding box to '{save_path}'")

    #print iou
    if iou is not None:
        print(f"IoU: {iou:.3f}")
        return pred_bbox, iou
    else:
        return pred_bbox
    return pred_bbox


















