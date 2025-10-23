import torch
import lpips
from torchvision import transforms
from PIL import Image
import os

loss_fn = lpips.LPIPS(net='alex')


def load_image(image_path):
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    img = transform(img).unsqueeze(0)
    return img


def calculate_lpips_batch(image_paths1, image_paths2):
    all_lpips_values = []

    for img1_path, img2_path in zip(image_paths1, image_paths2):
        img1 = load_image(img1_path)
        img2 = load_image(img2_path)

        with torch.no_grad():
            lpips_value = loss_fn(img1, img2)
            all_lpips_values.append(lpips_value.item())

    return all_lpips_values


# 示例用法
if __name__ == "__main__":
    real_image_dir = " "
    generated_image_dir = " "

    real_image_paths = [os.path.join(real_image_dir, img) for img in os.listdir(real_image_dir)]
    generated_image_paths = [os.path.join(generated_image_dir, img) for img in os.listdir(generated_image_dir)]

    # 确保真实图像和生成图像数量相同
    assert len(real_image_paths) == len(generated_image_paths), "图像数量不匹配！"

    lpips_values = calculate_lpips_batch(real_image_paths, generated_image_paths)

    for real_img, gen_img, lpips_value in zip(real_image_paths, generated_image_paths, lpips_values):
        print(f"真实图像: {real_img} | 生成图像: {gen_img} | LPIPS: {lpips_value}")