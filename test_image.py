import CNNmodel
import torch
import numpy as np
import PIL

# ========================== Configs ==================================
test_list = [("./test_01_73_IOL.jpg", 73),  # (image file, age)
             ("./test_02_60_Phakic.jpg", 60),
            ]
model_file = "./optosIOL_efficientnet_final.pth"
# ======================================================================

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = CNNmodel.OptosModel()
model.load_state_dict(torch.load(model_file))
model = model.to(device)
model.eval()

print("Testing started. Device: {}".format(device))
with torch.no_grad():
    for d in test_list:
        img = PIL.Image.open(d[0])
        age = d[1]

        x_img = np.array(img.resize((800, 800))).astype(np.float32)
        x_img = np.moveaxis(x_img, -1, 0)  # channel last --> channel first
        x_img = np.expand_dims(x_img, axis=0)
        x_img = torch.from_numpy(x_img)
        x_img = x_img.to(device)

        x_age = np.array([age, ], dtype=np.float32)
        x_age = np.expand_dims(x_age, axis=0)  # 배치 차원 추가
        x_age = torch.from_numpy(x_age)
        x_age = x_age.to(device)

        outputs = model(x_img, x_age)
        pred = torch.round(outputs).item()
        score = outputs.item()

        print(f"Image file: {d[0]}, Age: {d[1]} --> {'IOL' if score > 0.5 else 'Phakic'} ({score:.4f})")