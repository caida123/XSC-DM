from PIL import Image
import torch as t
from torchvision import transforms

toPIL = transforms.ToPILImage()
toT = transforms.ToTensor()


def padSingleMiddle(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(192, 192 + WH):
                for y in range(192, 192 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 192][y - 192]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleTop(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(64, 64 + WH):
                for y in range(192, 192 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 64][y - 192]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleLeft(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(192, 192 + WH):
                for y in range(64, 64 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 192][y - 64]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleRight(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(152, 152 + WH):
                for y in range(270, 270 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 152][y - 270]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleDown(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(220, 220 + WH):
                for y in range(192, 192 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 220][y - 192]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleLeftTop(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(100, 100 + WH):
                for y in range(100, 100 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 100][y - 100]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleRightTop(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(128, 128 + WH):
                for y in range(256, 256 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 128][y - 256]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleLeftDown(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(160, 160 + WH):
                for y in range(32, 32 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 160][y - 32]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def padSingleRightDown(value, add):
    for item in range(value, add):
        tensor_W = t.ones(3, 512, 512)
        wjp = Image.open(" " % item)
        tensor_wjp = toT(wjp)
        S = tensor_wjp.size()
        WH = S[1]
        for c in range(0, 3):
            for x in range(256, 256 + WH):
                for y in range(256, 256 + WH):
                    tensor_W[c][x][y] = tensor_wjp[c][x - 256][y - 256]
        nums = tensor_W.detach().numpy()
        tensors = t.tensor(nums)
        img = toPIL(tensors)
        img.save(" " % item)
        print(item)


def DoData(para, value, add):
    if (para == 1):
        padSingleMiddle(value=value, add=add)
    elif (para == 2):
        padSingleLeft(value=value, add=add)
    elif (para == 3):
        padSingleRight(value=value, add=add)
    elif (para == 4):
        padSingleTop(value=value, add=add)
    elif (para == 5):
        padSingleDown(value=value, add=add)
    elif (para == 6):
        padSingleLeftTop(value=value, add=add)
    elif (para == 7):
        padSingleRightTop(value=value, add=add)
    elif (para == 8):
        padSingleLeftDown(value=value, add=add)
    elif (para == 9):
        padSingleRightDown(value=value, add=add)

DoData(1, 1, 3198)
DoData(2, 1, 431)
DoData(3, 1, 111)
DoData(4, 1, 43)
DoData(5, 1, 52)
DoData(6, 1, 79)
DoData(7, 1, 19)
DoData(8, 1, 58)
DoData(9, 1, 21)