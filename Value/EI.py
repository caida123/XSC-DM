import cv2
import numpy as np


def calculate_edge_information(image):
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=5)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=5)
    edge_info = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    return np.sum(edge_info)/1000000


if __name__ == "__main__":

    image = cv2.imread(" ", cv2.IMREAD_GRAYSCALE)

    # 计算边缘信息
    edge_score = calculate_edge_information(image)
    print(f"边缘信息评分: {edge_score}")