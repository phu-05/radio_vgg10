import os
import numpy as np
import torchinfo
import torch
from matplotlib import pyplot as plt
from torch.utils.data import Dataset, DataLoader

from tools import radio_dataset,vanilla_vgg10, run_training, test_model, get_cm, plot_cm

def plot_dataset(dts:radio_dataset, build_dir:str):
    frame,mod,snr=dts[0]
    frame_transposed=frame.T
    plt.plot(frame_transposed)
    plt.savefig(f'{build_dir}/frame_0_time.jpeg', bbox_inches='tight',format='jpeg')
    plt.close()

    I=frame_transposed[:,0]
    Q=frame_transposed[:,1]
    plt.scatter(I,Q,c=np.arange(len(I)),cmap="viridis",s=30)
    plt.savefig(f'{build_dir}/frame_0_const.jpeg', bbox_inches='tight',format='jpeg')
    plt.close()


def run():
    build_dir="./my_first_run"
    os.makedirs(build_dir,exist_ok=True)

    mod_classes = ["BPSK", 
                    "QPSK", 
                    "8PSK",
                    "16QAM",
                    "32QAM", 
                    "64QAM", 
                    "128QAM", 
                    "256QAM",
                    "16APSK", 
                    "32APSK", 
                    "64APSK", 
                    "128APSK",
                    "FM", 
                    "AM-DSB-SC", 
                    "AM-SSB-SC"]
    snr_lower_bound=0.0
    snr_upper_bound=30.0
    snr_steps=2.0
    snr_classes = np.arange(snr_lower_bound,
                            snr_upper_bound+1.0,
                            snr_steps) 


    dataset_path="dataset/MatGenData_ppm20_rayleigh_int8_20260204.h5"
    dataset=radio_dataset(dataset_path)
    batch_size=1024
    data_loader_train = DataLoader(dataset, batch_size=batch_size, sampler=dataset.train_sampler)
    data_loader_test = DataLoader(dataset, batch_size=batch_size, sampler=dataset.test_sampler)
    data_loader_val = DataLoader(dataset, batch_size=batch_size, sampler=dataset.val_sampler)

    plot_dataset(dataset,build_dir)

    model=vanilla_vgg10()
    model.to('cuda')
    torchinfo.summary(model,input_size=(1,2,1024),depth=2)
    
    #train
    run_training(model,build_dir,data_loader_train, data_loader_val, batch_size)

    #load
    #load_path="my_first_run/model.pth"
    #model.load_state_dict(torch.load(load_path))


    (y_pred,y_exp,y_snr)=test_model(model,data_loader_test)
    cm=get_cm(y_pred,y_exp)
    plot_cm(cm,f"{build_dir}/cm.jpeg",labels=mod_classes)

    

def main():
    run()
    

main()
