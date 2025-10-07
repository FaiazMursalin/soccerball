import torch
import torch.nn as nn


class HeatmapCNN(nn.Module):

    '''
    a unet style cnn because convolution level cnn did not work on my first attempt as the ball is 
    very samll and after resizing the ball becomes a unit aand same wiht the coordinates
    you can see the previous implementation in the attempt 1 directory in the codebase


    The encoder compreseses the image into feature
    and teh decoder upsamples it back and reconstructs the heatmap
    the skip connections help in preserving the fine details

    for the heatmap the bright spot ==1 is the ball
    '''
    def __init__(self):
        super(HeatmapCNN, self).__init__()
        
        # Encoder, the encoder compreseses the image into feature


        # first encoder block input 3 channels output 64 channels kernel size 3 padding 1
        # we will follow this same patterns for the rest of the layers
        self.encoder_block1 = nn.Sequential(
            # 3 input channels (RGB), 64 output channels, kernel size 3, padding 1
            nn.Conv2d(3, 64, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(64),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True),
            # second convolutional layer input 64 to output 64 kernel size 3 padding 1(for betterment of local features)
            nn.Conv2d(64, 64, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(64),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True)
        )
        
        self.encoder_block2 = nn.Sequential(
            # first we reduce the spatial size by 2 (whiihc is basically downscale)
            #  intuition is there are 2 layers before
            nn.MaxPool2d(2),
            # 64 input channels, 128 output channels, kernel size 3, padding 1
            nn.Conv2d(64, 128, 3, padding=1),
            # batch normalization for activation stability while training it will be the same as the 
            # output layer of the prev conv layer
            nn.BatchNorm2d(128),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True),
            # second convolutional layer input 128 to output 128 kernel size 3 padding 1(for betterment of local features)
            nn.Conv2d(128, 128, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(128),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True)
        )

        #now we go a bit more deep to 256 channels
        self.encoder_block3 = nn.Sequential(
            # first we reduce the spatial size by 2 (whiihc is basically downscale)
            #  intuition is there are 2 layers before
            nn.MaxPool2d(2),
            # 128 input channels, 256 output channels, kernel size 3, padding 1
            nn.Conv2d(128, 256, 3, padding=1),
            # batch normalization for activation stability while training it will be the same as the 
            # output layer of the prev conv layer 256
            nn.BatchNorm2d(256),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True),
            # second convolutional layer input 256 to output 256 kernel size 3 padding 1(for betterment of local features)
            nn.Conv2d(256, 256, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(256),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True)
        )

        #final encoder block input 256 output 512 the most deepest my laptop can handle based on model parameters size
        self.encoder_block4 = nn.Sequential(
            # first we reduce the spatial size by 2 (whiihc is basically downscale)
            #  intuition is there are 2 layers before
            nn.MaxPool2d(2),
            # 256 input channels, 512 output channels, kernel size 3, padding 1
            nn.Conv2d(256, 512, 3, padding=1),
            # batch normalization for activation stability while training it will be the same as the 
            # output layer of the prev conv layer 512
            nn.BatchNorm2d(512),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True),
            # second convolutional layer input 512 to output 512 kernel size 3 padding 1(for betterment of local features)
            nn.Conv2d(512, 512, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(512),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True)
        )
        
        # Decoder block would gradualy upsample the feature maps back to reconstruct the heatmap



        #first we need to convolute the feature maps to reduce the channels from 512 to 256
        # then we will upsample it by 2 using transposed convolution
        #so upscaling from 4 to 3
        self.upsample3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        # then we will have 2 conv layers to refine the features
        # we will also concatenate the corresponding encoder features for better detail preservation
        self.decoder_block3 = nn.Sequential(
            #so we start with 512 input channels from the encoder last layer to 256 with padding 1
            nn.Conv2d(512, 256, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(256),
            # i wanted non linear activation so relu and we need to be consistent with the encoders activation 
            # fucntion wihc is a good idea
            nn.ReLU(inplace=True),
            # second convolutional layer input 256 to output 256 kernel size 3 padding 1(for betterment of local features)
            nn.Conv2d(256, 256, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(256),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True)
        )
        
        #same as before now upscaling from 3 to 2
        #so channels from 256 to 128 and stride 2
        self.upsample2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        # then we will have 2 conv layers to refine the features
        # we will also concatenate the corresponding encoder features for better detail preservation
        self.decoder_block2 = nn.Sequential(
            #so we start with 256 input channels from the encoder last layer to 128 with padding 1
            nn.Conv2d(256, 128, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(128),
            # i wanted non linear activation so relu and we need to be consistent with the encoders activation
            nn.ReLU(inplace=True),
            # second convolutional layer input 128 to output 128 kernel size 3 padding 1(for betterment of local features)
            nn.Conv2d(128, 128, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(128),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True)
        )

        #same as before now upscaling from 2 to 1
        #so channels from 128 to 64 and stride 2
        self.upsample1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        # then we will have 2 conv layers to refine the features
        # we will also concatenate the corresponding encoder features for better detail preservation
        self.decoder_block1 = nn.Sequential(
            #so we start with 128 input channels from the encoder last layer to 64 with padding 1
            nn.Conv2d(128, 64, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(64),
            # i wanted non linear activation so relu and we need to be consistent with the encoders activation
            nn.ReLU(inplace=True),
            # second convolutional layer input 64 to output 64 kernel size 3 padding 1(for betterment of local features)
            nn.Conv2d(64, 64, 3, padding=1),
            # batch normalization for activation stability while training
            nn.BatchNorm2d(64),
            # i wanted non linear activation so relu
            nn.ReLU(inplace=True)
        )
        
        # Final heatmap output
        self.final = nn.Sequential(
            # from 64 channels to 1 channel (heatmap)
            nn.Conv2d(64, 1, 1),
            # we want sigmoid for the final layer as we want the output to be between 0 and 1
            nn.Sigmoid()  
        )
    
    def forward(self, x):
        # saving intermeidate outputs for skip connections
        encoder_out1 = self.encoder_block1(x)
        encoder_out2 = self.encoder_block2(encoder_out1)
        encoder_out3 = self.encoder_block3(encoder_out2)
        encoder_out4 = self.encoder_block4(encoder_out3)

        # upsamples one by one, step by step and reconnect with the encoder features using skip connections
        #comnbines upsample with the corresponding encoder output
        decoder_in3 = self.upsample3(encoder_out4)
        #dim 1 for channel wise concatenation
        decoder_in3 = torch.cat([decoder_in3, encoder_out3], dim=1)
        decoder_out3 = self.decoder_block3(decoder_in3)

        #decoder level 2 same as before 
        decoder_in2 = self.upsample2(decoder_out3)
        decoder_in2 = torch.cat([decoder_in2, encoder_out2], dim=1)
        decoder_out2 = self.decoder_block2(decoder_in2)

        #decoder level 1 same as before
        decoder_in1 = self.upsample1(decoder_out2)
        decoder_in1 = torch.cat([decoder_in1, encoder_out1], dim=1)
        decoder_out1 = self.decoder_block1(decoder_in1)

        # Final heatmap output
        heatmap = self.final(decoder_out1)
        return heatmap