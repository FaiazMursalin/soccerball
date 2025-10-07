import torch.nn as nn


class CustomCNN(nn.Module):
    def __init__(self):
        super(CustomCNN, self).__init__()

        '''
        creating 4 layers which are sequential
        '''
        self.conv_layers = nn.Sequential(
            # layer 1
            # the input channel is 3 for rgb and after this layer output feature would be 32
            # kernel filter size is 7 for the first layer to capture from bigger windows we will minimize
            # this in the next layers,
            # stride is kept to 2 as we are down sampling and want to move 2 pixels initially but we will
            # reduce it to one when we disintegrate to more channels in the future layers
            # padding is kept to 3 to be consistent with the kernel filter size so that there is no mismatch with shapes
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),
            # activation function we are using is Relu
            nn.ReLU(),
            # we are using max pooling of size 2 so that it divides the H and W to half and takes the max
            # of that window size
            nn.MaxPool2d(2),

            # layer 2
            # same thing like before but this time, the out of previous becomes the in for the layer 2
            # kernel filter size decreased to 5x5
            # stride becomes 1 so that we dont miss any pixels in the hidden layers after the first layer
            # padding is decreased to 2 as kernel filter size is still big, 5x5
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2),
            # activation function we are using is Relu
            nn.ReLU(),
            # we are using max pooling of size 2 so that it divides the H and W to half and takes the max
            # of that window size
            nn.MaxPool2d(2),

            # layer 3
            # same thing like before but this time, the out of previous becomes the in for the layer 2
            # kernel filter size decreased to 3x3
            # stride is 1 so that we dont miss any pixels in the hidden layers after the second layer
            # padding is decreased to 1 as kernel filter size small now, 3x3
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            # activation function we are using is Relu
            nn.ReLU(),
            # we are using max pooling of size 2 so that it divides the H and W to half and takes the max
            # of that window size
            nn.MaxPool2d(2),

            # layer 4
            # same thing like before but this time, the out of previous becomes the in for the layer 2
            # kernel filter size decreased to 2x2
            # stride is 1 so that we dont miss any pixels in the hidden layers after the third layer
            # padding is decreased to 1 as kernel filter size small now, 3x3
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            # activation function we are using is Relu
            nn.ReLU(),
            # we are using adaptive average pooling of size 7x7 so that for the fully connected layer it always gets
            # a fixed sized input like 256x7x7 (can be any size but need to be consistent in the fully connected layer)
            # of that window size
            nn.AdaptiveAvgPool2d((7, 7))

        )

        # 3 fully connected layer for the bounding box prediction output
        self.fully_connected_layer = nn.Sequential(
            # input layer will be the output layer of the last layer and as we used 7x7 window size for adaptive
            # average pool we need to multiply
            # so one reduction is done to 512 after this
            nn.Linear(256 * 7 * 7, 512),
            # activation function for the reduction of neuron i am chosing relu to be consistent with the hidden layers
            nn.ReLU(),
            # we are doing a 50 percent dropout so that only half the neurons get fired up
            nn.Dropout(0.5),
            # then we again reduce it to 128 from 512
            nn.Linear(512, 128),
            # activation function for the reduction of neuron i am chosing relu to be consistent with the hidden layers
            nn.ReLU(),
            # then we again reduce it to 4 from 128 as the bounding box prediction would be xmin,ymin, xmax and ymax
            nn.Linear(128, 4),
            # for the final activation we are doing sigmoid because the targets are normalized and keeping between 0,1
            nn.Sigmoid()

        )

    def forward(self, x):
        '''
        flow of the neural network
        '''
        x = self.conv_layers(x)
        # we need to flatten it
        x = x.view(x.size(0), -1)
        # then fully connected layer
        x = self.fully_connected_layer(x)
        return x
