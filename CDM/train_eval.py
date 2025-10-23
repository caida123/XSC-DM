import os
from typing import Dict
import torch
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from CDM.DM import GaussianDiffusionSampler, GaussianDiffusionTrainer
from torchvision.utils import save_image
from CDM.model import model
from PIL import Image
from torchvision import transforms as transform

toPIL = transform.ToPILImage()
toTensor = transform.ToTensor()
toNor = transform.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def crop_image(image_path, x, y, width, height):
    image = Image.open(image_path)
    cropped_image = image.crop((x, y, x + width, y + height))
    cropped_image.show()


def train(modelConfig: Dict):
    device = torch.device(modelConfig["device"])
    dataloader = DataLoader()

    net_model = model(T=500, in_channels=6, out_channels=3, init_features=16).to(device)

    optimizer = torch.optim.AdamW(
        net_model.parameters(), lr=modelConfig["lr"], weight_decay=1e-4)

    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1)

    trainer = GaussianDiffusionTrainer(
        net_model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)

    # start training
    for e in range(modelConfig["epoch"]):
        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            for condition, tensor_wjp in tqdmDataLoader:
                # train
                optimizer.zero_grad()
                condition = condition.to(device)
                x_0 = tensor_wjp.to(device)

                loss = trainer(x_0, condition).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net_model.parameters(), modelConfig["grad_clip"])
                optimizer.step()
                tqdmDataLoader.set_postfix(ordered_dict={
                    "epoch": e,
                    "loss: ": loss.item(),
                    "img shape: ": x_0.shape,
                    "LR": optimizer.state_dict()['param_groups'][0]["lr"]
                })
        torch.save(net_model.state_dict(), os.path.join(
            modelConfig["save_weight_dir"], 'ckpt_' + str(e) + "_.pt"))


def eval(modelConfig: Dict):
    with torch.no_grad():
        for item in range(1, 2):
            img_input = Image.open(" ")
            img_wjp1 = Image.open(" ")

            tensorBJ1 = toTensor(img_input)
            tensorBJ1 = toNor(tensorBJ1)
            tensorBJ1 = tensorBJ1.unsqueeze(0)
            tensor_wjp1 = toTensor(img_wjp1)
            tensor_wjp1 = toNor(tensor_wjp1)
            S1 = tensor_wjp1.size()

            point_x1 = 150
            point_y1 = 130
            width1 = point_x1 + S1[1]
            height1 = point_y1 + S1[1]

            tensor_bj1 = torch.ones(3, 512, 512)
            for c in range(0, 3):
                for h in range(point_y1, height1):
                    for w in range(point_x1, width1):
                        tensor_bj1[c][h][w] = tensor_wjp1[c][h - point_y1][w - point_x1]

            tensor_bj1 = tensor_bj1.unsqueeze(0)

            tensor_bj = torch.cat((tensorBJ1, tensorBJ1, tensorBJ1, tensorBJ1, tensorBJ1, tensorBJ1,
                                   tensorBJ1, tensorBJ1, tensorBJ1, tensorBJ1, tensorBJ1, tensorBJ1), dim=0)
            tensor_wjp = torch.cat((tensor_bj1, tensor_bj1, tensor_bj1, tensor_bj1,
                                    tensor_bj1, tensor_bj1, tensor_bj1, tensor_bj1), dim=0)
            device = torch.device(modelConfig["device"])
            tensor_bj = tensor_bj.to(device=device)
            tensor_wjp = tensor_wjp.to(device=device)

            model = model(T=500, in_channels=6, out_channels=3, init_features=16)
            ckpt = torch.load(os.path.join(
                modelConfig["save_weight_dir"], modelConfig["test_load_weight"]), map_location=device)

            model.load_state_dict(ckpt)
            print("model load weight done.")
            model.eval()
            sampler = GaussianDiffusionSampler(
                model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)
            noisyImage = torch.randn(
                size=[modelConfig["batch_size"], 3, 512, 512], device=device)

            sampledImgs = sampler(noisyImage, tensor_bj, tensor_wjp)

            saveNoisy = torch.clamp(noisyImage * 0.5 + 0.5, 0, 1)
            save_image(saveNoisy, os.path.join(
                modelConfig["sampled_dir"], "NoisyNoGuidenceImgs.png"), nrow=modelConfig["nrow"])
            sampledImgs = sampledImgs * 0.5 + 0.5  # [0 ~ 1]

            save_image(sampledImgs, os.path.join(
                modelConfig["sampled_dir"], "__duffsionImgs_high.png"), nrow=modelConfig["nrow"])

            sampledImgs1 = sampledImgs[0]

            print(sampledImgs)
            img_sample1 = toPIL(sampledImgs1)
            img_sample1.save(" ")
