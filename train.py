import dataread
import mymodel
import random
import os
import time
import torch
import torchvision
import torch.nn as nn
from torch.utils.data import DataLoader
# from torchinfo import summary
from torch import optim
import tqdm
import numpy as np

# =====================================================================
# Image only version
# ========================== Configs ==================================
base_folder = "Z:\\연구 - 진행중\\OptosIOL"
dicom_folder = base_folder + "\\data\\train set"
temp_folder = base_folder + "\\data\\temp"
data_excel_file = base_folder + "\\data\\20231229_PP.xlsx"
csv_save_folder = base_folder + "\\data"
img_list_pkl_file = base_folder + "\\data\\image_list.pkl"
model_save_folder = base_folder + "\\models\\image_only2"
model = mymodel.MyModelImageOnly()
load_from_pickle = True

test_set_size = 200
val_set_size = 300
batch_size = 10
num_epochs = 30
auto_stop_tolerance = 15  # N epoch 이상 진전이 없으면 학습 종료.
# ======================================================================

# ========================= prepare data ===============================
if load_from_pickle:
    img_list = dataread.load_pickle(img_list_pkl_file)
else:
    img_list = dataread.get_image_list(dicom_folder, True, None)
    dataread.save_pickle(img_list, img_list_pkl_file)

test_list = img_list[:test_set_size]
train_list = img_list[test_set_size:]

dataread.save_as_csv(test_list, os.path.join(csv_save_folder, "test_list.csv"))
dataread.save_as_csv(train_list, os.path.join(csv_save_folder, "train_list.csv"))

# random.shuffle(train_list)
val_dataset = dataread.ImageDataset(train_list[:val_set_size], dicom_folder=dicom_folder, temp_folder=temp_folder, phase='val')
train_dataset = dataread.ImageDataset(train_list[val_set_size:], dicom_folder=dicom_folder, temp_folder=temp_folder, phase='train')

val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
dataloader_dict = {'train': train_dataloader, 'val': val_dataloader}
# batch_iterator = iter(train_dataloader)
# inputs, label = next(batch_iterator)

print("Data loading completed. 1) Train: %d, 2) Val: %d, 3) Test:%d" % (len(train_list) - val_set_size, val_set_size, len(test_list)))
# ============================ model and training setup ===============

# summary(model, input_size=[(batch_size, 3, 800, 800), (batch_size, 1)])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCELoss()
criterion = criterion.to(device)
model = model.to(device)


# ====================== checkpoint recovery ==========================
start_epoch = 0
best_acc = 0.0
tolerance_cnt = 0
last_chkpt_file = ""
for f in os.listdir(model_save_folder):
    if f.split('_')[0] == "Checkpoint" and os.path.splitext(f)[1] == ".tar":
        checkpoint = torch.load(os.path.join(model_save_folder, f))
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optim_state_dict'])
        last_chkpt_file = f
        break

# ========================== train begin ==============================

print("\nTraining started. Device: {}".format(device))
time_start = time.time()

for epoch in range(start_epoch, num_epochs):
    print('\n[Epoch {}/{}]   best-accuracy: {:.4f}'.format(epoch+1, num_epochs, best_acc))
    print('-'*40)
    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()
        else:
            model.eval()
        epoch_loss = 0.0
        epoch_corrects = 0

        for x_img, x_age, labels in tqdm.tqdm(dataloader_dict[phase]):
            x_img = x_img.to(device)
            x_age = x_age.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(x_img)
                preds = torch.round(outputs)
                loss = criterion(outputs, labels)
                if phase == 'train':
                    loss.backward()
                    optimizer.step()
                epoch_loss += loss.item() * x_img.size(0)
                epoch_corrects += torch.sum(preds == labels.data)

        epoch_loss = epoch_loss / len(dataloader_dict[phase].dataset)
        epoch_acc = epoch_corrects.double() / len(dataloader_dict[phase].dataset)

        print('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))

        if phase == 'val':
            if epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict()
                model_filename = "Epoch_{:04d}_Loss_{:.4f}_Acc_{:.4f}.pth".format(epoch+1, epoch_loss, epoch_acc)
                torch.save(best_model_wts, os.path.join(model_save_folder, model_filename))
                print(">> model saved. {}".format(model_filename))
                tolerance_cnt = 0
            else:
                tolerance_cnt += 1
                print("Tolerance count increased to {}/{}".format(tolerance_cnt, auto_stop_tolerance))

    # epoch checkpoint update
    if last_chkpt_file != "":
        os.remove(os.path.join(model_save_folder, last_chkpt_file))
    last_chkpt_file = "Checkpoint_Epoch_{:d}_Loss_{:.4f}_Acc_{:.4f}.tar".format(epoch + 1, epoch_loss, epoch_acc)
    torch.save({
                'epoch': epoch,
                'best_acc': best_acc,
                'model_state_dict': model.state_dict(),
                'optim_state_dict': optimizer.state_dict()}
               , os.path.join(model_save_folder, last_chkpt_file))

    # auto-stop
    if tolerance_cnt >= auto_stop_tolerance:
        print("Maximum tolerance reached. Training finished.")
        break

time_elapsed = time.time() - time_start
print('Training completed in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
print('Best val. Acc: {:.4f}'.format(best_acc))
