import torch
import timm
import numpy as np

from einops import repeat, rearrange
from einops.layers.torch import Rearrange

from timm.models.layers import trunc_normal_
from timm.models.vision_transformer import Block

      
def reconstruct_from_order_difference(order_diff, signal, time_step=1):
    # print("time_step=",time_step)
    initial_values = signal[:, :, :time_step]  # Shape: (batch_size, num_channels, time_step)
    # print("initial_values.shape=",initial_values.shape)
    first_order_diff = order_diff[:,:,:-time_step] * time_step
    reconstructed_signal = torch.zeros_like(first_order_diff)
    # print("first_order_diff.shape=",first_order_diff.shape)
    
    for i in range(time_step):
        cumulative_sum = torch.cumsum(first_order_diff[:,:,i::time_step], dim=2)  # Scale differences by time_step
        # print("cumulative_sum.shape=",cumulative_sum.shape)
        cumulative_sum = cumulative_sum + signal[:, :, i:i+1]
        reconstructed_signal[:,:,i::time_step] = cumulative_sum
        
    reconstructed_signal = torch.cat([initial_values, reconstructed_signal], dim=2)

    return reconstructed_signal



def recover_signal_from_cumulative_auc(cumulative_auc, signal_initial, auc_sign=None, time_step=1):
    """
    Recover the original signal from cumulative AUC using the trapezoidal rule.

    Parameters:
        cumulative_auc (torch.Tensor): Cumulative AUC tensor of shape (batch_size, num_beats, sequence_length).
        signal_initial (torch.Tensor): Tensor containing the initial value of the signal (batch_size, num_beats, 1).
        auc_sign (str, optional): Specifies whether the signal was shifted to non-negative values. Default is None.
        time_step (int): Time step used in the trapezoidal rule.

    Returns:
        torch.Tensor: Recovered signal tensor of shape (batch_size, num_channels, sequence_length).
    """
    # Initialize the signal tensor
    signal = torch.zeros_like(cumulative_auc)
    # print("time_step=",time_step)
    # Set the first value of the signal to match the initial value
    signal[:, :, :time_step] = signal_initial[:, :, :time_step]

    # Recover the rest of the signal iteratively
    for i in range(time_step, cumulative_auc.size(2)):
        if i == time_step:
            # For the first point after the initial value
            signal[:, :, i] = (2 * cumulative_auc[:, :, i] / time_step) - signal[:, :, i-time_step]
        else:
            # For all subsequent points
            auc_diff = cumulative_auc[:, :, i] - cumulative_auc[:, :, i - 1]
            signal[:, :, i] = (2 * auc_diff / time_step) - signal[:, :, i - time_step]

    # If the signal was shifted, reverse the shift
    if auc_sign == 'positive':
        min_val = signal_initial.min(dim=2, keepdim=True)[0]
        signal = signal + min_val

    return signal


def reconstruct_signal(signal, auc_sign, time_step=1):
    signal_from_first_order = reconstruct_from_order_difference(signal[:,1,:,:], signal[:,0,:,:], time_step=time_step)
    recon_from_first_order = reconstruct_from_order_difference(signal[:,2,:,:], signal[:,1,:,:], time_step=time_step)
    signal_from_second_order = reconstruct_from_order_difference(recon_from_first_order, signal[:,0,:,:], time_step=time_step)
    recon_from_auc = recover_signal_from_cumulative_auc(signal[:,3,:,:], signal[:, 0, :, :], auc_sign, time_step=time_step)
    combined = torch.stack([signal[:,0,:,:], signal_from_first_order, signal_from_second_order, recon_from_auc], dim=1)
    return combined

class AE_Encoder(torch.nn.Module):
    def __init__(self,
                 image_size=(32, 32),
                 patch_size=(2,2),
                 emb_dim=192,
                 num_layer=12,
                 num_head=3,
                 channel = 4,
                 tau = 0.1, 
                 dict_dim=1024
                 ) -> None:
        super().__init__()
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size[0] // patch_size[0]) * (image_size[1] // patch_size[1]), 1,  emb_dim ))
        self.patchify = torch.nn.Conv2d(channel, emb_dim, kernel_size=(patch_size[0], patch_size[1]), stride=(patch_size[0], patch_size[1])) 
        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])  
        self.layer_norm = torch.nn.LayerNorm(emb_dim)
        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, img):
        # img = self.conv(img)
        patches = self.patchify(img)
        patches = rearrange(patches, 'b c h w -> (h w) b c')
        patches = patches + self.pos_embedding
        patches = rearrange(patches, 't b c -> b t c')
        features = self.layer_norm(self.transformer(patches))
        return features

class AE_Decoder(torch.nn.Module):
    def __init__(self,
                  image_size=(32, 32),
                  patch_size=(2,2),
                  emb_dim=192,
                  num_layer=4,
                  num_head=3,
                  channel = 4,
                  tau = 0.1, 
                  dict_dim=1024,
                  combine_method = None,
                  auc_sign = 'negative',
                  ) -> None:
        super().__init__()
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size[0] // patch_size[0]) * (image_size[1] // patch_size[1]), 1, emb_dim ))
        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])       
        self.layer_norm = torch.nn.LayerNorm(emb_dim)
        self.init_weight()
        
        self.head = torch.nn.Linear(emb_dim, channel * patch_size[0]*patch_size[1])      
        self.patch2img = Rearrange('(h w) b (c p1 p2) -> b c (h p1) (w p2)', 
                            p1=patch_size[0], p2=patch_size[1], h=image_size[0] // patch_size[0], w=image_size[1] // patch_size[1])
        
        self.channel = channel
        self.combine_method = combine_method
        self.auc_sign = auc_sign
     
        if self.combine_method is not None:
            self.combine_method = combine_method
            if combine_method == "conv":
                self.combiner = torch.nn.Conv2d(in_channels=channel, out_channels=1, kernel_size=1)
            elif combine_method == "weighted_sum":
                self.weights = torch.nn.Parameter(torch.ones(channel) / channel)
            elif combine_method == "weighted_sum_pixel":
                self.weights = torch.nn.Parameter(torch.ones(1, channel, image_size[0], image_size[1]) / channel)
            
    def init_weight(self):
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, features, mask=None):  
        features = features + self.pos_embedding
        features = self.transformer(features)
        features = rearrange(features, 'b t c -> t b c')
        patches = self.head(features)
        img = self.patch2img(patches)

        if self.combine_method is not None:
            recovered_img = reconstruct_signal(img, self.auc_sign)     
            masked_positions = ~mask.bool()  # Where values are masked (bool tensor)
            first_channel_values = recovered_img[:, 0, :, :]  # Shape: (num_img, num_beat, length)

            for c in range(recovered_img.shape[1]):  # Loop over channels
                recovered_img[:, c, :, :][masked_positions[:, c, :, :]] = first_channel_values[masked_positions[:, c, :, :]]
            
            if self.combine_method == "conv":
                # Use 1x1 convolution to combine channels
                predicted_img = self.combiner(recovered_img)
            elif self.combine_method == "weighted_sum":
                # Normalize weights and compute the weighted sum
                weights = torch.nn.functional.softmax(self.weights, dim=0)
                predicted_img = torch.sum(recovered_img * weights.view(1, -1, 1, 1), dim=1, keepdim=True)
            elif  self.combine_method == "weighted_sum_pixel":
                # Pixel-wise weighted sum
                weights = torch.nn.functional.softmax(self.weights, dim=1)  # Normalize across channels
                predicted_img = torch.sum(recovered_img * weights, dim=1, keepdim=True)
            else:
                raise ValueError(f"Unsupported combine method: {self.combine_method}")
            return predicted_img, img
        else:
            return img
        
class AE_ViT(torch.nn.Module):
    def __init__(self,
                 image_size=(16, 136),
                 patch_size=(8, 8),
                 emb_dim=192,
                 encoder_layer=12,
                 encoder_head=3,
                 decoder_layer=4, # 8
                 decoder_head=3,
                 combine_method = None,
                 output_channel = 4,
                 auc_sign='negative',
                 input_channel = 4,
                 tau = 0.1, 
                 dict_dim=1024
                 ) -> None: 
        super().__init__()
        self.encoder = AE_Encoder(image_size, patch_size, emb_dim, encoder_layer, encoder_head, channel = input_channel, tau = tau, dict_dim=dict_dim)
        self.decoder = AE_Decoder(image_size, patch_size, emb_dim, decoder_layer, decoder_head, channel=output_channel, tau = tau, dict_dim=dict_dim, \
                                   combine_method=combine_method, auc_sign=auc_sign)

    def forward(self, img, mask):
        # print("img.shape=",img.shape)
        features = self.encode(img)
        # print("features.shape=",features.shape)
        predicted_img = self.decode(features, mask)
        return predicted_img
    
    def encode(self, img):
        return self.encoder(img)
    
    def decode(self, features, mask):
        return self.decoder(features, mask)
    