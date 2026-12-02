import cv2
img = cv2.imread('rock.png', cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (32, 32))
with open("rock_paper/image.h", "w") as f:
    f.write("const uint8_t input_image[1024] = {")
    f.write(",".join(str(i) for i in img.flatten()))
    f.write("};")
