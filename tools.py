import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from matplotlib import pyplot as plt
import time

class radio_dataset(Dataset):
    all_IQ=[]
    all_mod=[]
    all_snr=[]
    train_sampler:torch.utils.data.SubsetRandomSampler
    val_sampler:torch.utils.data.SubsetRandomSampler
    test_sampler:torch.utils.data.SubsetRandomSampler
    def __init__(self,dataset_path:str,fpmsc:int=4096):
        iq_key="all_IQ_8bit"
        mod_key="all_labels"
        snr_key="all_SNRs"

        np.random.seed(2021) #maintain deterministic randomness
        print(f"loading {dataset_path}")
        h5_file = h5py.File(dataset_path,'r')
        print(f"All available keys: {list(h5_file.keys())}")
        self.all_IQ = h5_file[iq_key]
        self.all_mod = h5_file[mod_key][:,0].flatten()
        self.all_snr = h5_file[snr_key][:,0].flatten()
        print(f"Raw values shape: {self.all_IQ.shape}")
        print(f"Raw values min/max range: {np.min(self.all_IQ)}, {np.max(self.all_IQ)}, {self.all_IQ.dtype}")
        print(f"Labels shape: {self.all_mod.shape}")
        print(f"SNR shape: {self.all_snr.shape}")
        
        train_indices = []
        test_indices = []
        val_indices = []
        # fpmsc: frames per mod snr combination, the dataset is organized as mod major, snr minor
        # each mod-snr-combination has fpsmc frames, we split those fpsmc frames uniformly to train, test, val indices
        for i in range(0,len(self.all_IQ),fpmsc):
            indices_subclass=list(range(i,i+fpmsc))
            split = int(np.ceil(0.8 * fpmsc)) #split 80,10,10
            split2 = int(np.ceil(0.9 * fpmsc))
            
            np.random.shuffle(indices_subclass)
            
            train_indices_subclass = indices_subclass[:split]
            val_indices_subclass = indices_subclass[split:split2]
            test_indices_subclass = indices_subclass[split2:]
            
            train_indices.extend(train_indices_subclass)
            test_indices.extend(test_indices_subclass)
            val_indices.extend(val_indices_subclass) 
        
        self.train_sampler = torch.utils.data.SubsetRandomSampler(train_indices)
        self.val_sampler = torch.utils.data.SubsetRandomSampler(val_indices)
        self.test_sampler = torch.utils.data.SubsetRandomSampler(test_indices)
        
        print('Training set size: ',len(self.train_sampler))
        print('Val set size: ',len(self.val_sampler))
        print('Test set size: ',len(self.test_sampler))
    
    def __getitem__(self, idx):
        # transpose frame into Pytorch channels-first format (NCL = -1,2,1024)
        return self.all_IQ[idx].transpose(), self.all_mod[idx], self.all_snr[idx]

def vanilla_vgg10()->nn.Sequential:
    filters_conv = 64
    filters_dense = 128
    class VGG10(nn.Module):
        def __init__(self):
            super().__init__()
            
            # Conv block 1
            self.conv1 = nn.Conv1d(2, filters_conv, 3, padding=1)
            self.bn1 = nn.BatchNorm1d(filters_conv)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool1d(2)
            
            # Conv block 2
            self.conv2 = nn.Conv1d(filters_conv, filters_conv, 3, padding=1)
            self.bn2 = nn.BatchNorm1d(filters_conv)
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool1d(2)
            
            # Conv block 3
            self.conv3 = nn.Conv1d(filters_conv, filters_conv, 3, padding=1)
            self.bn3 = nn.BatchNorm1d(filters_conv)
            self.relu3 = nn.ReLU()
            self.pool3 = nn.MaxPool1d(2)
            
            # Conv block 4
            self.conv4 = nn.Conv1d(filters_conv, filters_conv, 3, padding=1)
            self.bn4 = nn.BatchNorm1d(filters_conv)
            self.relu4 = nn.ReLU()
            self.pool4 = nn.MaxPool1d(2)
            
            # Conv block 5
            self.conv5 = nn.Conv1d(filters_conv, filters_conv, 3, padding=1)
            self.bn5 = nn.BatchNorm1d(filters_conv)
            self.relu5 = nn.ReLU()
            self.pool5 = nn.MaxPool1d(2)
            
            # Conv block 6
            self.conv6 = nn.Conv1d(filters_conv, filters_conv, 3, padding=1)
            self.bn6 = nn.BatchNorm1d(filters_conv)
            self.relu6 = nn.ReLU()
            self.pool6 = nn.MaxPool1d(2)
            
            # Conv block 7
            self.conv7 = nn.Conv1d(filters_conv, filters_conv, 3, padding=1)
            self.bn7 = nn.BatchNorm1d(filters_conv)
            self.relu7 = nn.ReLU()
            self.pool7 = nn.MaxPool1d(2)
            
            self.flatten = nn.Flatten()
            
            # Dense block 1
            self.fc1 = nn.Linear(filters_conv*8, filters_dense)
            self.bn8 = nn.BatchNorm1d(filters_dense)
            self.relu8 = nn.ReLU()
            
            # Dense block 2
            self.fc2 = nn.Linear(filters_dense, filters_dense)
            self.bn9 = nn.BatchNorm1d(filters_dense)
            self.relu9 = nn.ReLU()
            
            # Output layer
            self.fc3 = nn.Linear(filters_dense, 15, bias=True)
    
        def forward(self, x):
            # Conv blocks
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
            x = self.pool4(self.relu4(self.bn4(self.conv4(x))))
            x = self.pool5(self.relu5(self.bn5(self.conv5(x))))
            x = self.pool6(self.relu6(self.bn6(self.conv6(x))))
            x = self.pool7(self.relu7(self.bn7(self.conv7(x))))
            
            x = self.flatten(x)
            
            # Dense blocks
            x = self.relu8(self.bn8(self.fc1(x)))
            x = self.relu9(self.bn9(self.fc2(x)))
            x = self.fc3(x)
            
            return x
    return VGG10()

def train(model, train_loader, optimizer, criterion):
    # Save losses here and make sure model is in training mode.
    losses = []
    model.train()    

    # Iterate over the data and train
    for (inputs, target, snr) in tqdm(train_loader, desc="Training Batches"):#, leave=False):   
        #if gpu is not None:
        inputs = inputs.to('cuda').float()
        target = target.to('cuda')
                
        # forward pass
        output = model(inputs)
        loss = criterion(output, target)
        
        # backward pass + run optimizer to update weights
        optimizer.zero_grad() 
        loss.backward()
        optimizer.step()
        
        # keep track of loss value
        losses.append(loss.cpu().detach().numpy())
    return losses

def test(model, test_loader):    
    # ensure model is in eval mode
    model.eval() 
    y_true = []
    y_pred = []
   
    with torch.no_grad():
        for (inputs, target, snr) in tqdm(test_loader, desc="Testing Batches", leave=False):
            #if gpu is not None:
            inputs = inputs.to('cuda').float()
            target = target.to('cuda')
            output = model(inputs)
            pred = output.argmax(dim=1, keepdim=True)
            y_true.extend(target.tolist()) 
            y_pred.extend(pred.reshape(-1).tolist())
        
    return accuracy_score(y_true, y_pred)

def create_loss_plot(losses, save_dir, title="Training loss", xlabel="Iterations", ylabel="Loss"):
    x_axis = [i for i in range(len(losses))]
    plt.plot(x_axis,losses)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(save_dir, bbox_inches='tight',format='jpeg')
    plt.close();

def run_training(model, build_dir:str, dtrain, dval, batch_size):
    chpt_path=f"{build_dir}/model.pth"

    num_epochs = 100
    early_stop = 10
    min_epochs=50
    
    gpu="cuda"
    model = model.to(gpu)
    
    # loss criterion and optimizer
    criterion = nn.CrossEntropyLoss()
    criterion = criterion.to(gpu)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=1)
    
    
    running_loss = []
    running_test_acc = []
    training_time=time.time()
    best_val_acc = float('-inf')
    count = 0
    for epoch in tqdm(range(num_epochs), desc="Epochs"):
            loss_epoch = train(model, dtrain, optimizer, criterion)
            val_acc = test(model, dval)
            print("Epoch %d: Training loss = %f, validation accuracy = %f" % (epoch, np.mean(loss_epoch), val_acc))
    
            if val_acc > best_val_acc:
                torch.save(model.state_dict(), chpt_path)
                print(f'Model checkpoint is saved in {chpt_path}')
                best_val_acc = val_acc
                count = 0
            else:
                count+=1
    
            running_loss.append(loss_epoch)
            running_test_acc.append(val_acc)
            lr_scheduler.step()

            # Plot training loss over epochs
            loss_per_epoch = [np.mean(loss_per_epoch) for loss_per_epoch in running_loss]
            create_loss_plot(loss_per_epoch,f"{build_dir}/training_loss.jpg")
            
            # Plot test accuracy over epochs
            acc_per_epoch = [np.mean(acc_per_epoch) for acc_per_epoch in running_test_acc]
            create_loss_plot(acc_per_epoch,f"{build_dir}/training_acc.jpg", title="Test accuracy", ylabel="Accuracy [%]")
        
            if (count > early_stop and epoch>=min_epochs) or (val_acc>=1.0):
                print("Stopping early")
                break
                
    
    training_time=time.time()-training_time
    print(f'total training time: {training_time}')
    
    #SAVE MODEL
    # Save the trained parameters to disk
    torch.save(model.state_dict(), chpt_path)

def test_model(model,data_test,output_num=15):
    # Run inference on validation data
    y_exp = np.empty((0))
    y_snr = np.empty((0))
    y_pred = np.empty((0,output_num))
    model.eval()
    with torch.no_grad():
        for data in tqdm(data_test, desc="Batches"):
            inputs, target, snr = data
            #if gpu is not None:
            inputs = inputs.to('cuda').float()
            output = model(inputs)
            y_pred = np.concatenate((y_pred,output.cpu()))
            y_exp = np.concatenate((y_exp,target))
            y_snr = np.concatenate((y_snr,snr))

    return (y_pred,y_exp,y_snr)

def get_cm(y_pred,y_exp,total_class=15,normalized:bool=True):
    conf = np.zeros([total_class,total_class])
    confnorm = np.zeros([total_class,total_class])
    for i in range(len(y_exp)):
        j = int(y_exp[i])
        k = int(np.argmax(y_pred[i,:]))
        conf[j,k] = conf[j,k] + 1
    
    if (not normalized):
        return conf
    
    for i in range(0,total_class):
        confnorm[i,:] = conf[i,:] / np.sum(conf[i,:])

    return confnorm

def plot_cm(cm, file, cmap=plt.cm.Blues, labels=[]):
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90)
    plt.yticks(tick_marks, labels)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    plt.grid(visible=True, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.savefig(file, bbox_inches='tight',format='jpeg') 
    plt.close()
