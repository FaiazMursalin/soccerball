import torch
from HeatMapEncDecCNN import HeatmapCNN
from Utility import predict_single_image


# Initialize model
model = HeatmapCNN()

# Load trained model
model.load_state_dict(torch.load('soccer_ball_detector_heatmap.pth', weights_only=True))
model.to('cuda')

#true box
true_bbox = [260, 250, 290, 260]
# Predict single image
predict_single_image(
    model,
    image_path='Soccerball/train/img_1_jpeg.rf.88c8c2b59a4bcc5bc346c1eca6ae1b8b.jpg',
    device='cuda',
    crop_size=512,
    save_path='single_prediction_result.png',
    true_bbox=true_bbox
)