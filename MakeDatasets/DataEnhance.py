import cv2 as cv
from math import *

def rot():
    for item in range(1, 2):
        for angle in range(1, 4):
            img = cv.imread(" " % item)
            x = 10 * angle
            degree = x
            height, width = img.shape[:2]

            M = cv.getRotationMatrix2D((width / 2, height / 2), degree, 1)
            heightNew = int(width * fabs(sin(radians(degree))) + height * fabs(cos(radians(degree))))
            widthNew = int(height * fabs(sin(radians(degree))) + width * fabs(cos(radians(degree))))

            M[0, 2] += (widthNew - width) / 2
            M[1, 2] += (heightNew - height) / 2

            im_rotate = cv.warpAffine(img, M, (widthNew, heightNew), borderValue=(255, 255, 255))
            im_rotate = cv.resize(im_rotate, (256, 256))
            # cv.imshow("test", im_rotate)
            cv.imwrite(" " % (angle, item), im_rotate)
            cv.waitKey()
            cv.destroyAllWindows()
            print(angle)

        print(item)


    for item in range(1, 2):
        for angle in range(1, 4):
            img = cv.imread(" " % item)
            x = 90 * angle
            degree = x
            height, width = img.shape[:2]

            M = cv.getRotationMatrix2D((width / 2, height / 2), degree, 1)
            heightNew = int(width * fabs(sin(radians(degree))) + height * fabs(cos(radians(degree))))
            widthNew = int(height * fabs(sin(radians(degree))) + width * fabs(cos(radians(degree))))

            M[0, 2] += (widthNew - width) / 2
            M[1, 2] += (heightNew - height) / 2

            im_rotate = cv.warpAffine(img, M, (widthNew, heightNew), borderValue=(255,255,255))
            # im_rotate = cv.resize(im_rotate, (128, 128))
            # cv.imshow("test", im_rotate)
            cv.imwrite(" " % (angle, item), im_rotate)
            cv.waitKey()
            cv.destroyAllWindows()
            print(angle)
        print(item)


def flip():
    from PIL import Image
    for item in range(1, 2):
        image = Image.open(" " % item)
        flipped_image = image.transpose(Image.FLIP_LEFT_RIGHT)
        flipped_image = flipped_image.transpose(Image.FLIP_TOP_BOTTOM)
        flipped_image.save(" " % item)
        print(item)

def rots():
    import numpy as np
    from PIL import Image
    import imageio
    for item in range(1, 2):
        image = Image.open(" " % item)
        array = np.asarray(image)

        rotated_array = np.rot90(array, k=1)

        imageio.imsave(" " % item, rotated_array)
        print(item)

# flip()
# rots()