import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.models import inception_v3
from PIL import Image
from scipy.special import softmax
import os


def load_images(image_paths):
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    images = []
    for img_path in image_paths:
        img = Image.open(img_path).convert('RGB')
        img = transform(img)
        images.append(img)

    return torch.stack(images)


def calculate_inception_score(image_paths, model, num_splits=10):
    model.eval()
    all_probs = []

    images = load_images(image_paths).to(device)

    with torch.no_grad():
        for i in range(0, len(images), 32):
            batch = images[i:i + 32]
            output = model(batch)  # Forward pass
            probs = softmax(output.cpu().numpy(), axis=1)
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs)

    scores = []
    for i in range(num_splits):
        part = all_probs[i::num_splits]
        p_y = np.mean(part, axis=0)  # Mean probabilities for this split
        kl_divergence = np.sum(part * (np.log(part + 1e-10) - np.log(p_y + 1e-10)), axis=1)
        scores.append(np.exp(np.mean(kl_divergence)))

    return np.mean(scores)


# 示例用法
if __name__ == "__main__":
    image_dir = " "

    image_paths = [os.path.join(image_dir, img) for img in os.listdir(image_dir) if
                   img.endswith(('.png', '.jpg', '.bmp'))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = inception_v3(pretrained=True).to(device)

    is_score = calculate_inception_score(image_paths, model)
    print(f"Inception Score: {is_score}")