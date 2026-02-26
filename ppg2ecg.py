'''
When proprecessing signal image, the padding method might influences the resutls: padding with 0 or first/last values
'''
import os
import argparse
import math
import torch
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import Compose, Normalize
from tqdm import tqdm
import matplotlib.pyplot as plt
# from AE_ppg2ecg_v3 import *
from vit_model import *
import torch.nn as nn
from utils import setup_seed
#from MTL_align import AlignedMTLBalancer, AlignedMTLUBBalancer
from signal_image import *
from metrics import *
from torch.utils.data import Dataset, DataLoader
import numpy as np
from datetime import datetime
from torch.utils.data import Subset
from scipy import stats as st
import torch.nn.functional as F
    
class PairDataset(Dataset):
    def __init__(self, X, Y, mask, label, transform=None):
        """
        Args:
            X: Tensor of input images (PPG signals).
            Y: Tensor of target images (ECG signals).
            transform: Transformation to apply to both X and Y.
        """
        print("X.size()=",X.size())
        print("Y.size()=",Y.size())
        assert X.size() == Y.size(), "Input and target tensors must have the same shape"
        self.data_X = X
        self.data_Y = Y
        self.data_mask = mask
        self.label = label
        self.transform = transform
        self.sampling_rate = 125
        self.all_ws = Y.shape[-1]*Y.shape[-2]
        self.sigma = 1
        self.scaled_exp = True
    def expand_rpeaks(self, rpeaks):
        if len(rpeaks) == 0:
            return np.zeros(self.all_ws), np.zeros(self.all_ws)
        normal_rpeaks = np.zeros(self.all_ws)
        onehot_rpeaks = np.zeros(self.all_ws)
        for rpeak in rpeaks:
            nor_rpeaks = st.norm.pdf(
                np.arange(0, self.all_ws), loc=rpeak, scale=self.sigma)
            normal_rpeaks = normal_rpeaks + nor_rpeaks
            # onthot expands (-50 ~ +70)
            st_ix = np.clip(
                rpeak-50//(1000/self.sampling_rate), 0, self.all_ws)
            ed_ix = np.clip(
                rpeak+70//(1000/self.sampling_rate), 0, self.all_ws)
            st_ix = np.int64(st_ix)
            ed_ix = np.int64(ed_ix)
            onehot_rpeaks[st_ix:ed_ix] = 1
        # scale to [0, 1]
        if self.scaled_exp:
            normal_rpeaks = (normal_rpeaks - np.min(normal_rpeaks))
            normal_rpeaks = normal_rpeaks/np.ptp(normal_rpeaks)
        return np.array(normal_rpeaks), np.array(onehot_rpeaks)
    
    def __len__(self):
        return self.data_X.size(0)

    def __getitem__(self, index):
        x = self.data_X[index]
        y = self.data_Y[index]
        mk = self.data_mask[index]
        labl = self.label[index]
        ecg = y[0].flatten()

        rpeaks = rpeak_detection(ecg, sampling_rate=125)  
            
        normal_rpeaks, onehot_rpeaks = self.expand_rpeaks(rpeaks)
        exp_rpeaks = torch.from_numpy(
            normal_rpeaks.reshape(1, -1)).type(torch.FloatTensor)
        rpeaks_arr = torch.from_numpy(
            onehot_rpeaks.reshape(1, -1)).type(torch.LongTensor)

        if self.transform:
            x = self.transform(x) 
            y = self.transform(y) 
        return x, y, mk, labl, exp_rpeaks
    
    

def format_hrv_value(value, sampling_rate=125):
    return f"{(value / sampling_rate) * 1000:.2f}" if value is not None else "N/A"


def visualize(real_ecg, ecg_gen, ppg, test_id, epoch, path, num_samples=1024):

    img_path = os.path.join(path, f'plots/{test_id}/')
    if not os.path.exists(img_path):
        os.makedirs(img_path)

    # Calculate the number of segments
    num_segments = len(real_ecg) // num_samples

    for i in range(2):
        # Define the start and end indices for the current segment
        start = i * num_samples
        end = start + num_samples

        # Extract the current segment
        real_segment = real_ecg[start:end]
        gen_segment = ecg_gen[start:end]
        ppg_segment = ppg[start:end]

        # Calculate metrics for the current segment
        prd, rmse, r_hrv, t_hrv, p_hrv, qrs_area, pr_interv, rt_intev, rt_amp = calculate_metrics(real_segment, gen_segment)

        # Create a figure for the current segment
        plt.figure(figsize=(15, 6))

        # Plot original and generated ECG signals
        plt.subplot(2, 1, 1)
        plt.plot(real_segment, color='red', label='Real')
        plt.plot(gen_segment, color='blue', label='Generated')
        plt.legend()
        plt.title(
            f" PRD: {prd:.2f}; RMSE: {rmse:.2f}\n"
            f"R-HRV: Mean={format_hrv_value(r_hrv[0])}/{format_hrv_value(r_hrv[1])} ms\n"
            f"T-HRV: Mean={format_hrv_value(t_hrv[0])}/{format_hrv_value(t_hrv[1])} ms\n"
            f"P-HRV: Mean={format_hrv_value(p_hrv[0])}/{format_hrv_value(p_hrv[1])} ms\n"
            f"QRS area = {qrs_area[0]:.2f}/{qrs_area[1]:.2f}\n"
            f"PR interval = {pr_interv[0]:.2f}/{pr_interv[1]:.2f} ms\n"
            f"RT interval = {rt_intev[0]:.2f}/{rt_intev[1]:.2f} ms\n"
            f"RT amplitude difference = {rt_amp[0]:.2f}/{rt_amp[1]:.2f}\n",
            fontsize=12, weight="bold"
        )

        # Plot PPG signal for the same segment
        plt.subplot(2, 1, 2)
        plt.plot(ppg_segment, color='red', label='PPG Signal')
        plt.xlabel('Time')
        plt.legend()
        plt.title(f"Epoch {epoch} (Signal {test_id[i]} -Segment {i + 1})", fontsize=14)
        # Save the figure
        fig_filename = os.path.join(img_path, f'epoch{epoch}_signal{test_id}_segment{i + 1}.png')
        if epoch % 200 == 0:
            plt.savefig(fig_filename)
        
        plt.show()
        plt.close()
   
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    auc_sign = 'negative'
    combine_method = None ## 'weighted_sum' #'conv'   
    output_channel = 1
    input_channel = 4
    tau = 0.1
    dict_dim = 2048

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_device_batch_size', type=int, default=512)
    parser.add_argument('--base_learning_rate', type=float, default=1.5e-4)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--mask_ratio', type=float, default=0.05)
    parser.add_argument('--total_epoch', type=int, default=2000)
    parser.add_argument('--warmup_epoch', type=int, default=200)
    parser.add_argument('--test_id',type=str, default='0322') 
    
    args = parser.parse_args()
    
    parser.add_argument('--results_path', type=str, default=f'./results/')
         

    setup_seed(args.seed)
    
    args = parser.parse_args()
    if not os.path.exists(args.results_path):
        os.makedirs(args.results_path )

    batch_size = args.batch_size
    load_batch_size = min(args.max_device_batch_size, batch_size)

    assert batch_size % load_batch_size == 0
    steps_per_update = batch_size // load_batch_size
    
    test_ids = [args.test_id]
    x_train, y_train, train_mask, train_label, x_test, y_test, test_mask, test_label = load_data(batch_size, test_ids, patch_size[0], auc_sign, time_step=1)
   
    
    train_transform = Compose([
         # RandomHorizontalFlip(),  # 50% chance of horizontal flip
         # RandomRotation(10),  # Rotate the image by up to 10 degrees
         Normalize(mean=[0.0, 0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0, 1.0]) 
         ])
    test_transform = Compose([
         Normalize(mean=[0.0, 0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0, 1.0])  
         ])
      
    train_dataset = PairDataset(x_train, y_train,  train_mask, train_label, transform = train_transform)
    test_dataset = PairDataset(x_test, y_test, test_mask, test_label, transform = test_transform)

    dataloader = torch.utils.data.DataLoader(train_dataset, load_batch_size, shuffle=True, num_workers=4)
    writer = SummaryWriter(os.path.join('logs', 'ppg2ecg', 'vit'))
    
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
 
    model = AE_ViT(image_size=( x_train.shape[-2], x_train.shape[-1]), patch_size=patch_size, combine_method=combine_method, \
                    output_channel= output_channel, auc_sign=auc_sign, \
                        input_channel=input_channel, tau = tau, dict_dim=dict_dim).to(device)
    # model = torch.load(args.results_path + 'last.pth', map_location='cuda:0')
    optim = torch.optim.AdamW(model.parameters(), lr=args.base_learning_rate * args.batch_size / 256, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    lr_func = lambda epoch: min((epoch + 1) / (args.warmup_epoch + 1e-8), 0.5 * (math.cos(epoch / args.total_epoch * math.pi) + 1))
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_func)
    
    def smoothl1_loss(signal1, signal2):
        loss = nn.SmoothL1Loss(reduction='mean')(signal1, signal2)
        return loss
    
    class QRSLoss(nn.Module):
        def __init__(self, beta=1):
            super(QRSLoss, self).__init__()
            self.beta = beta

        def forward(self, input, target, exp_rpeaks):
            input = input.view((input.shape[0], -1))
            target = target.view((target.shape[0], -1))
            return F.l1_loss(
                input*(1+self.beta*exp_rpeaks), target*(1+self.beta*exp_rpeaks))
        
    qrsloss = QRSLoss(beta=0.5)
    
    step_count = 0
    optim.zero_grad()
    
    for e in range(args.total_epoch):
        model.train()
        losses = []
        losses2 = []
        for ppg, ecg, mask, label, exp_rpeaks in tqdm(iter(dataloader)):
            step_count += 1
            ppg = ppg.to(device)
            ecg = ecg.to(device)
            mask = mask.to(device)
            exp_rpeaks = exp_rpeaks.to(device)
            features = model.encode(ppg[:,:input_channel,:,:])
            if combine_method is not None:
                # print("combine_method is:",combine_method)
                predicted_img, img4= model.decode(features, mask)
                # print("predicted_img.shape=",predicted_img.shape)
                # print("ecg.shape=",ecg.shape)
                loss1 = torch.mean((predicted_img.squeeze() - ecg[:,0,:,:]) ** 2) 
                loss1 += qrsloss(predicted_img.squeeze(), ecg[:,0,:,:], exp_rpeaks)
                loss2 = torch.mean((img4 - ecg[:,:output_channel,:,:]) ** 2) 
                loss = loss1 + loss2
            else:
                predicted_img= model.decode(features, mask)
                if output_channel == 1:
                    target = ecg[:,0,:,:]
                    loss = torch.mean((predicted_img.squeeze() - target) ** 2) 
                    # loss = smoothl1_loss(predicted_img.squeeze(), target)
                    # print("using smooth L1 loss!")
                    # loss += qrsloss(predicted_img.squeeze(), target, exp_rpeaks)
                else:
                    loss = torch.mean((predicted_img - ecg[:,:output_channel,:,:]) ** 2) 
            
            losses.append(loss.item())
 
            
            loss.backward()
            if step_count % steps_per_update == 0:
                optim.step()
                optim.zero_grad()

        lr_scheduler.step()
        avg_loss_masked = sum(losses) / len(losses)
        
        writer.add_scalar('AE_loss_masked', avg_loss_masked, global_step=e)
        print(f'In epoch {e}, aver￼age traning loss is {avg_loss_masked}.')
        if(e+1)%500 == 0:
            AE_chk_path = args.results_path+f"AE_vit{e}.pth"
            torch.save(model, AE_chk_path)
        torch.save(model, args.results_path+'last.pth')
        
        def recover_signal(img, img_mask):
            recovered_signal = []
            for b in range(img.shape[0]):  # Iterate over batch dimension
                for l in range(img.shape[1]):  # Iterate over num_beats
                    mask = img_mask[b,l,:]  # Extract the mask for this beat (1D tensor of length)
                    beat = img[b,l,:]  # Extract the beat (4 channels, length)
                    # print("beat.shape=",beat.shape)
                    # print("mask.shape=",mask.shape)
                    masked_beat = beat[mask.bool()] 
                    
                    recovered_signal.extend(masked_beat)

                    
            return recovered_signal
                    
        
        def validate(model, test_dataset, name='validation'):
            model.eval()
            with torch.no_grad():
                ppg_img = torch.stack([test_dataset[i][0] for i in range(8)])
                ecg_img = torch.stack([test_dataset[i][1] for i in range(8)])
                mask = torch.stack([test_dataset[i][2] for i in range(8)])
                # print(test_dataset[0])
                label = torch.stack([torch.tensor(int(test_dataset[i][3])) for i in range(8)])
                ppg_img = ppg_img.to(device)
                ecg_img = ecg_img.to(device)
                if output_channel == 1 or combine_method is not None:
                    ecg_img = ecg_img[:,0,:,:].unsqueeze(1).to(device)
                else:
                    ecg_img = ecg_img[:,:input_channel,:,:].to(device)
                
                if combine_method is not None:
                    predicted_ecg_img, _ = model(ppg_img[:,:input_channel,:,:], mask)
                else:
                    predicted_ecg_img = model(ppg_img[:,:input_channel,:,:], mask)
                # print("predicted_ecg_img.shape=",predicted_ecg_img.shape)
                # print("ecg_img.shape=",ecg_img.shape)
                
                img = torch.cat([predicted_ecg_img[:2], ecg_img[:2]], dim=0)
                img = rearrange(img, '(v h1 w1) c h w -> c (h1 h) (w1 v w)', w1=2, v=2)
                writer.add_image('AE_image', (img + 1) / 2, global_step=e)
                
                # Normalize the image to the range [0, 1] for visualization
                img = (img + 1) / 2  # Assumes the input image range is [-1, 1]
                img = img.clamp(0, 1)  # Ensure the values are in [0, 1] range
                
                # Convert to numpy and permute dimensions for Matplotlib (C, H, W) -> (H, W, C)
                img = img.permute(1, 2, 0).cpu().numpy()
            
                # Plot the image grid using Matplotlib
                fig, ax = plt.subplots(figsize=(35, 1))
                ax.set_title(f'{name} signal({label[0]}, {label[1]})\n {args.results_path}', fontsize=30)
                ax.imshow(img)
                ax.axis('off')  # Hide axes for cleaner visualization
            
                plt.show()
                
                
                ### Batch samples are from the same signal
                tgt_img = ecg_img[:,0,:,:].cpu().numpy()
                input_img = ppg_img[:,0,:,:].cpu().numpy()
                gen_img = predicted_ecg_img[:,0,:,:].cpu().numpy()
                # print("tgt_img.shape=",tgt_img.shape)
                real_ecg  = recover_signal(tgt_img, mask[:,0,:,:])
                ppg = recover_signal(input_img, mask[:,0,:,:])
                ecg_gen = recover_signal(gen_img, mask[:,0,:,:])
                
                # val_sig = tgt_img.view(tgt_img.size(0), -1).cpu().numpy()  # Flatten to (batch_size, sequence_length)
                # gen_sig = gen_img.view(gen_img.size(0), -1).cpu().numpy()
                # input_signal = input_img.view(input_img.size(0), -1).cpu().numpy()

                # ecg_gen = []
                # real_ecg = []
                # ppg = []
                # for i in range(8):
                #     real_ecg.extend(val_sig[i])
                #     ecg_gen.extend(gen_sig[i])
                #     ppg.extend(input_signal[i])
                    
                ecg_gen = np.array(ecg_gen)
                real_ecg = np.array(real_ecg)
                ppg = np.array(ppg)
                print("ecg_gen.shape=",ecg_gen.shape)
                path = args.results_path+ f'{name}_results/'
                if not os.path.exists(path):
                    os.makedirs(path)
            
                visualize(real_ecg, ecg_gen, ppg, label, e+1, path)
    
        if (e+1) % 20 == 0:
            indices = torch.randperm(len(train_dataset))
            train_samples = Subset(train_dataset, indices)
            # print(len(train_samples))
            validate(model, train_samples, name='train')
            validate(model, test_dataset, name='validation')
