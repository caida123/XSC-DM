from RGM.diffusion.train_eval import train, eval
import torch


def main(model_config=None):
    modelConfig = {
        "state": "train",  # or eval
        "epoch": 101,
        "batch_size": 24,
        "T": 1000,
        "channel": 96,
         "channel_mult": [1, 2, 3, 4],
        "attn": [2],
        "num_res_blocks": 2,
        "dropout": 0.15,
        "lr": 1e-4,
        "multiplier": 2.,
        "beta_1": 1e-4,
        "beta_T": 0.02,
        "img_size": 128,
        "grad_clip": 1.,
        "device": "cuda:0",
        "training_load_weight": None,
        "save_weight_dir": " ",
        "test_load_weight": " ",
        "sampled_dir": " ",
        "sampledNoisyImgName": "NoisyNoGuidenceImgs.png",
        "sampledImgName": "SampledNoGuidenceImgs.png",
        "nrow": 3
    }
    if model_config is not None:
        modelConfig = model_config
    if modelConfig["state"] == " ":
        train(modelConfig)
    else:
        eval(modelConfig)


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    main()
