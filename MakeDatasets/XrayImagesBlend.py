from PIL import Image
import numpy as np
import imageio


def blendFusion(value, add):
    for item in range(value, add):
        bjlow = Image.open(" ")
        bjhigh = Image.open(" ")

        wjphigh = Image.open(" ")
        wjplow = Image.open(" ")

        num_bjhigh = np.array(bjhigh).astype(np.float32)
        num_bjlow = np.array(bjlow).astype(np.float32)
        num_wjphigh = np.array(wjphigh).astype(np.float32)
        num_wjplow = np.array(wjplow).astype(np.float32)

        for item_X in range(0, 512):
            for item_Y in range(0, 512):
                num_bjhigh[item_X][item_Y] = (num_wjphigh[item_X][item_Y]) * (num_bjhigh[item_X][item_Y])
                num_bjlow[item_X][item_Y] = (num_wjplow[item_X][item_Y]) * (num_bjlow[item_X][item_Y])
                num_bjhigh[item_X][item_Y] = num_bjhigh[item_X][item_Y] / 15200
                num_bjlow[item_X][item_Y] = num_bjlow[item_X][item_Y] / 15200

        num_bjhigh = num_bjhigh.astype(np.uint16)
        num_bjlow = num_bjlow.astype(np.uint16)
        imageio.imsave(" ", num_bjhigh)
        imageio.imsave(" ", num_bjlow)
        print(item)

# blendFusion(1, 2)
