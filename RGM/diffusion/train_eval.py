import os
from typing import Dict
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import torchvision

from RGM.diffusion import GaussianDiffusionSampler, GaussianDiffusionTrainer
from RGM.diffusion.model import UNet
from RGM.diffusion.scheduler import GradualWarmupScheduler
from torchvision import transforms

toPIL = transforms.ToPILImage()


def train(modelConfig: Dict):
    device = torch.device(modelConfig["device"])
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = torchvision.datasets.ImageFolder(root=" ",
                                               transform=transform)
    dataloader = DataLoader(
        dataset, batch_size=modelConfig["batch_size"], shuffle=True, num_workers=1, drop_last=True, pin_memory=True)

    # model setup
    net_model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"],
                     attn=modelConfig["attn"],
                     num_res_blocks=modelConfig["num_res_blocks"], dropout=modelConfig["dropout"]).to(device)
    optimizer = torch.optim.AdamW(
        net_model.parameters(), lr=modelConfig["lr"], weight_decay=1e-4)

    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1)

    warmUpScheduler = GradualWarmupScheduler(
        optimizer=optimizer, multiplier=modelConfig["multiplier"], warm_epoch=modelConfig["epoch"] // 10,
        after_scheduler=cosineScheduler)

    trainer = GaussianDiffusionTrainer(
        net_model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)

    for e in range(modelConfig["epoch"]):
        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            for images, labels in tqdmDataLoader:
                # train
                optimizer.zero_grad()
                x_0 = images.to(device)
                loss = trainer(x_0).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net_model.parameters(), modelConfig["grad_clip"])
                optimizer.step()  # 更新参数
                tqdmDataLoader.set_postfix(ordered_dict={
                    "epoch": e,
                    "loss: ": loss.item(),
                    "img shape: ": x_0.shape,
                    "LR": optimizer.state_dict()['param_groups'][0]["lr"]
                })
        warmUpScheduler.step()
        if (e >= 20):
            torch.save(net_model.state_dict(), os.path.join(
                modelConfig["save_weight_dir"], 'res_ckpt_' + str(e) + "_.pt"))
        if ((e % 5) == 0):
            torch.save(net_model.state_dict(), os.path.join(
                modelConfig["save_weight_dir"], 'res_ckpt_' + str(e) + "_.pt"))

def eval(modelConfig: Dict):
    # load model and evaluate
    with torch.no_grad():

        device = torch.device(modelConfig["device"])
        model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"],
                     attn=modelConfig["attn"],
                     num_res_blocks=modelConfig["num_res_blocks"], dropout=0.)
        ckpt = torch.load(os.path.join(
            modelConfig["save_weight_dir"], modelConfig["test_load_weight"]), map_location=device)
        model.load_state_dict(ckpt)
        print("model load weight done.")

        model.eval()
        sampler = GaussianDiffusionSampler(
            model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)

        noisyImage = torch.randn(
            size=[modelConfig["batch_size"], 3, 128, 128], device=device)
        saveNoisy = torch.clamp(noisyImage * 0.5 + 0.5, 0, 1)
        save_image(saveNoisy, os.path.join(
            modelConfig["sampled_dir"], modelConfig["sampledNoisyImgName"]), nrow=modelConfig["nrow"])

        sampledImgs = sampler(noisyImage)
        sampledImgs = sampledImgs * 0.5 + 0.5  # [0 ~ 1]
        save_image(sampledImgs, os.path.join(
            modelConfig["sampled_dir"], modelConfig["sampledImgName"]), nrow=modelConfig["nrow"])

        sampledImgs1 = sampledImgs[0]
        img_sample1 = toPIL(sampledImgs1)
        num_sample1 = np.array(img_sample1)
        sampledImgs1 = torch.tensor(num_sample1)
        sampledImgs1 = sampledImgs1.permute(2, 0, 1)
        img_sample1 = toPIL(sampledImgs1)
        img_sample1.show("img1")
        img_sample1.save(" ")

        sampledImgs2 = sampledImgs[1]
        img_sample2 = toPIL(sampledImgs2)
        num_sample2 = np.array(img_sample2)
        sampledImgs2 = torch.tensor(num_sample2)
        sampledImgs2 = sampledImgs2.permute(2, 0, 1)
        img_sample2 = toPIL(sampledImgs2)
        img_sample2.show("img2")
        img_sample2.save(" ")

        sampledImgs3 = sampledImgs[2]
        img_sample3 = toPIL(sampledImgs3)
        num_sample3 = np.array(img_sample3)
        sampledImgs3 = torch.tensor(num_sample3)
        sampledImgs3 = sampledImgs3.permute(2, 0, 1)
        img_sample3 = toPIL(sampledImgs3)
        img_sample3.show("img3")
        img_sample3.save(" ")

        sampledImgs4 = sampledImgs[3]
        img_sample4 = toPIL(sampledImgs4)
        num_sample4 = np.array(img_sample4)
        sampledImgs4 = torch.tensor(num_sample4)
        sampledImgs4 = sampledImgs4.permute(2, 0, 1)
        img_sample4 = toPIL(sampledImgs4)
        img_sample4.show("img4")
        img_sample4.save(" ")

        sampledImgs5 = sampledImgs[4]
        img_sample5 = toPIL(sampledImgs5)
        num_sample5 = np.array(img_sample5)
        sampledImgs5 = torch.tensor(num_sample5)
        sampledImgs5 = sampledImgs5.permute(2, 0, 1)
        img_sample5 = toPIL(sampledImgs5)
        img_sample5.show("img5")
        img_sample5.save(" ")

        sampledImgs6 = sampledImgs[5]
        img_sample6 = toPIL(sampledImgs6)
        num_sample6 = np.array(img_sample6)
        sampledImgs6 = torch.tensor(num_sample6)
        sampledImgs6 = sampledImgs6.permute(2, 0, 1)
        img_sample6 = toPIL(sampledImgs6)
        img_sample6.show("img6")
        img_sample6.save(" ")
