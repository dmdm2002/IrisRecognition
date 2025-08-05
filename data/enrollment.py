# Center image 구하기
import glob
import os
import numpy as np
from PIL import Image
import shutil
import csv

root = 'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp'
folds = ['db1_classify', 'db2_classify']
enrolled_images = []

enrolled_images_path = 'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp/enrolled_images/'

def euclidean_distance(x, y):
    return np.linalg.norm(x - y)


for fold in folds:
    path = os.path.join(root, fold)
    ids = glob.glob(os.path.join(path, '*'))


    for idx, user_id in enumerate(ids):
        images = glob.glob(os.path.join(user_id, '*'))

        best_distance = float('inf')
        best_image_path = None

        for image_path in images:
            temp_images = images.copy()
            temp_images.remove(image_path)

            image = np.array(Image.open(image_path).convert('RGB').resize((224, 224)))
            distance_sum = 0

            for temp_image_path in temp_images:
                temp_image = np.array(Image.open(temp_image_path).convert('RGB').resize((224, 224)))
                distance_sum += euclidean_distance(image, temp_image)

            avg_distance = distance_sum / len(temp_images)

            if avg_distance < best_distance:
                best_distance = avg_distance
                best_image_path = image_path

        user_id = os.path.basename(user_id)
        enrolled_images.append([user_id, best_distance, best_image_path])
        print(f'[{idx}/{len(ids)}] Update Enrolled Image [{user_id}]--> [{best_distance}] !!!')

        os.makedirs(os.path.join(enrolled_images_path, fold, user_id), exist_ok=True)
        shutil.copy(best_image_path, os.path.join(enrolled_images_path, fold, user_id))

    with open(os.path.join(enrolled_images_path, fold, 'enrolled_images.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['user_id', 'best_distance', 'best_image_path'])
        writer.writerows(enrolled_images)
