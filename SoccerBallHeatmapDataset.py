import torch
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
import os
import random
from Utility import generate_gaussian_heatmap

class SoccerBallHeatmapDataset(Dataset):
    def __init__(self, root_dir, crop_size=512, transform=None, augment=True):
        '''
        Dataset for Soccer Ball Detection using Heatmaps
        root dir = path to the dataset root directory
        crop_size = size of the square crop around the ball in pixels
        transform = torchvision transforms to apply to the cropped image for preprocessing not doing it as of now
        augment = whether to apply random shifts to the crop for data augmentation which is set to true 
        '''
        #saving basic parameters
        self.root_dir = root_dir
        self.crop_size = crop_size
        self.transform = transform
        self.augment = augment
        
        #reading annotations file containing bounding boxes and images
        annotations_path = os.path.join(root_dir, '_annotations.csv')
        df_annotations = pd.read_csv(annotations_path)
        #filtering only location-of-ball annotations from the class column
        self.ball_annotations = df_annotations[df_annotations['class'] == 'Location-of-ball'].reset_index(drop=True)
        
        print(f"Loaded {len(self.ball_annotations)} ball annotations from {root_dir}")
    
    def __len__(self):
        #retuen the number of ball annotations that is the total samples
        return len(self.ball_annotations)
    
    def __getitem__(self, idx):
        #loading the images and corresponding annotations which is the boudning box coordinates
        ann = self.ball_annotations.iloc[idx]
        img_path = os.path.join(self.root_dir, ann['filename'])
        image = Image.open(img_path).convert('RGB')
        
        # calculating the center of the ball from the bounding box coordinates
        ball_center_x = (ann['xmin'] + ann['xmax']) / 2
        ball_center_y = (ann['ymin'] + ann['ymax']) / 2
        
        img_width, img_height = image.size
        
        # crop around ball
        #so i i crop a square region around the ball so the model always sees the ball in the center of the image
        # but not exactly in the center
        #if augment is true i apply random shifts to the crop for data augmentation
        if self.augment:
            #applying random shifts to the crop center whcih 25% of the crop size
            random_shift_x = random.randint(-self.crop_size//4, self.crop_size//4)
            random_shift_y = random.randint(-self.crop_size//4, self.crop_size//4)
        else:
            # if augment not true then no shift
            random_shift_x = 0
            random_shift_y = 0

        #calculating the crop coordinates ensuring they are within image boundaries
        crop_x1 = int(max(0, ball_center_x - self.crop_size//2 + random_shift_x))
        crop_y1 = int(max(0, ball_center_y - self.crop_size//2 + random_shift_y))
        crop_x2 = int(min(img_width, crop_x1 + self.crop_size))
        crop_y2 = int(min(img_height, crop_y1 + self.crop_size))
        
        # Adjust crop if it goes beyond image boundaries
        if crop_x2 - crop_x1 < self.crop_size:
            crop_x1 = max(0, crop_x2 - self.crop_size)
        if crop_y2 - crop_y1 < self.crop_size:
            crop_y1 = max(0, crop_y2 - self.crop_size)
        

        #doing the crop here based on the calculated coordinates
        cropped_img = image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
        
        # after cropping the ball center changes so we we need to recalcualte` so that the ball 
        # is in the center of the cropped image`
        center_x_crop = ball_center_x - crop_x1
        center_y_crop = ball_center_y - crop_y1
        
        # instead of binary mask we generate a gaussian heatmap centered at the ball location in the cropped image
        # such that in the heatmap of 2d array the bright is 1 that is the ball and the rest is 0
        # we use a sigma value to control the spread of the gaussian
        heatmap = generate_gaussian_heatmap(
            center_x_crop, center_y_crop, 
            self.crop_size, self.crop_size,
            # the sigma controls how wide the glow is around the ball center 
            # if the sigma is too low the model may find it hard to learn and if it too big the model may 
            # find it hard to localize the ball accurately
            sigma=10
        )
        
        # we need the bounding box later for calcualting the iou
        # i had to scale it back to the resoultuion of the cropped seize to make the resolution independent
        bbox_x1 = (ann['xmin'] - crop_x1) / self.crop_size
        bbox_y1 = (ann['ymin'] - crop_y1) / self.crop_size
        bbox_x2 = (ann['xmax'] - crop_x1) / self.crop_size
        bbox_y2 = (ann['ymax'] - crop_y1) / self.crop_size
        
        # i also clamped between 0-1 to avoid any issues interms of edges and to stabilize the training
        bbox_x1 = max(0, min(1, bbox_x1))
        bbox_y1 = max(0, min(1, bbox_y1))
        bbox_x2 = max(0, min(1, bbox_x2))
        bbox_y2 = max(0, min(1, bbox_y2))
        
        # now i need to combine all the above to one tensor to return
        bbox = torch.tensor([bbox_x1, bbox_y1, bbox_x2, bbox_y2], dtype=torch.float32)
        #converting heatmap to tensor, numpy array to tensor
        heatmap = torch.tensor(heatmap, dtype=torch.float32).unsqueeze(0)
        

        #transform is currently false if it is turned true then we can apply some torchvision transforms here
        # on the cropped images
        if self.transform:
            cropped_img = self.transform(cropped_img)
        
        #we return the model cropped images, heatmap tensors, and normalized bbox tensors
        return cropped_img, heatmap, bbox