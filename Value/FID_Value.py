import torch
import torchvision.transforms as transforms
from torchvision.models import inception_v3
from scipy.linalg import sqrtm
import numpy as np
from PIL import Image
import os


def get_inception_features(images, model, device):
    with torch.no_grad():
        features = model(images.to(device))
    return features.cpu().numpy()


def calculate_fid(real_image_paths, generated_image_paths, device, batch_size=32):
    model = inception_v3(pretrained=True, transform_input=False).to(device).eval()

    real_features = []
    generated_features = []

    for i in range(0, len(real_image_paths), batch_size):
        batch_paths = real_image_paths[i:i + batch_size]
        batch_images = preprocess_images(batch_paths, device)
        real_features.append(get_inception_features(batch_images, model, device))

    real_features = np.concatenate(real_features)

    for i in range(0, len(generated_image_paths), batch_size):
        batch_paths = generated_image_paths[i:i + batch_size]
        batch_images = preprocess_images(batch_paths, device)
        generated_features.append(get_inception_features(batch_images, model, device))

    generated_features = np.concatenate(generated_features)

    mu_real = np.mean(real_features, axis=0)
    mu_gen = np.mean(generated_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_gen = np.cov(generated_features, rowvar=False)

    diff = mu_real - mu_gen
    cov_sqrt = sqrtm(sigma_real.dot(sigma_gen))

    fid = diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * cov_sqrt)
    return fid


def preprocess_images(image_paths, device):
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

    return torch.stack(images).to(device)


# 示例用法
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_image_dir = " "
    generated_image_dir = " "

    real_image_paths = [os.path.join(real_image_dir, img) for img in os.listdir(real_image_dir)]
    generated_image_paths = [os.path.join(generated_image_dir, img) for img in os.listdir(generated_image_dir)]

    fid_value = calculate_fid(real_image_paths, generated_image_paths, device, batch_size=32)
    print(f"FID: {fid_value}")