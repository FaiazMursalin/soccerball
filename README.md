# Soccerball Detection Project

Learning was unstable and imprecise due to the previous direct regression approach's attempt to estimate the bounding box coordinates `[xmin, ymin, xmax, ymax]` directly from images.  This approach lacked spatial awareness; the model was aware of *what* features pointed to the ball but not *where* it was.  Optimization became challenging due to the large drops in IoU caused by small prediction errors in coordinates. The old attempted code can be found in the old_Attemptcode_basic_regression directory.

I tried cropping to let the model know about the localization but the accuracy never goes beyond 0.001%. Besides after resizing the ball was so small compared to the entire dimension a small pixel change when predicting makes it off significantly during training. it makes the ball a unit and the bbox also becomes a unit.

I also tried with original shape of the image it always predicts way too off from the true box. Thats why after working for 2-3 nights and cannot make the simple regression model work for a small ball i changed my model to a Unet style.

The heatmap-based method, on the other hand, preserves spatial context and offers smoother gradients during training by learning a 2D probability map that depicts the likely ball position.  The heatmap peak is then used to determine the bounding box, which strengthens, stabilizes, and improves the model's ability to locate the soccer ball.

## Dataset
 Download the dataset from the link below and put it in the root directory
 https://drive.google.com/file/d/1p6sHdhY7OhNCbO2wpWmfuil-5hYl82n8/view



## Training
Run the heatmap_training.py file for training. It would generate predictions on 5 images from the test set after training with the file name Prediction_soccerball.png

### Run script

`python heatmap_training.py`

## Plot
To plot the graphs just run the plot graph file

`python plot_graph.py`

it plots the losses and iou accuracy for every epochs and saves it as `trainingLoss_accuracy_curves.png`



## Testing

For testing purpose you need to provide the path for the image in line number 18 in the python file `predict_single_purpose.py` and if there is a true bounding box to compare for that image you should change line number number 14 of the same file which looks like this 

true_bbox = [260, 250, 290, 260]

if no true box is there just remove line number 22 or just pass None for true_bbox.

The accuracy is printed in the terminal and the predicted bounding box coordinates are in the image itself at the bottom in the generated image `single_prediction_result.png` file.

To run the test code:

`python predict_single_image.py`


## trained model

The trained model can be found in the drive folder below:

https://drive.google.com/drive/folders/1qFe7JrarHinFoxQVtnle2QV4DquNqaFD?usp=drive_link

Download both of the .pth file and keep it in the root directory. One `training_progress.pth` has all the checkpoints utilized for plotting and the `soccer_ball_detector_heatmap.pth` has the weights of the best model.