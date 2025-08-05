import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from PIL import Image
import shutil
import csv
from models.convnext import convnext_small
import random

# Constants
BATCH_SIZE = 16

def seed_everything(seed):
    torch.manual_seed(seed) #torch를 거치는 모든 난수들의 생성순서를 고정한다
    torch.cuda.manual_seed(seed) #cuda를 사용하는 메소드들의 난수시드는 따로 고정해줘야한다
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
seed_everything(42)


# Paths
MODEL_PATH = r"D:\recognition\CASIA_Distance\convnext_small_crop\db1_trained_by_paper_LR003_2a3_retrain_bat16\train_db1\saved_model_epoch_110.pth"
DB_PATH_test = r"C:\Users\8138\Desktop\DB\CASIAv4\CASIA_Ver4_Distance\db2_reflection_random_classify(50to1.7)"

DISTANCE_CSV_PATH = r"D:\recognition\CASIA_Distance\convnext_small_crop\temp/distances.csv"
ROC_CURVE_SAVE_PATH = r"D:\recognition\CASIA_Distance\convnext_small_crop\temp/roc_curve.png"
HISTOGRAM_PROB_SAVE_PATH = r"D:\recognition\CASIA_Distance\convnext_small_crop\temp/histogram_prob.png"
HISTOGRAM_FREQ_SAVE_PATH = r"D:\recognition\CASIA_Distance\convnext_small_crop\temp/histogram_freq.png"
ENROLLED_IMAGES_PATH = r"D:\recognition\CASIA_Distance\convnext_small_crop\temp\enrolled_images_classify"
# Create directories for enrolled images
os.makedirs(ENROLLED_IMAGES_PATH, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Custom Dataset for Image Loading
class IrisDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {}
        self.idx_to_class = {}

        for idx, label in enumerate(sorted(os.listdir(root_dir))):
            self.class_to_idx[label] = idx
            self.idx_to_class[idx] = label

        for label in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, label)
            for img_name in os.listdir(class_dir):
                self.image_paths.append(os.path.join(class_dir, img_name))
                self.labels.append(self.class_to_idx[label])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# Define the data augmentation
data_transforms = {
    'test': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# Load the dataset
dataset = IrisDataset(DB_PATH_test, transform=data_transforms['test'])
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)


model = convnext_small(pretrained=False)
model.head=nn.Identity()

# models=models.cuda()
model.load_state_dict(torch.load(MODEL_PATH), strict=False)
model = model.to(device)
model.eval()

# Define the ResNet Model for Feature Extraction (remove the last fc layer)


# Function to compute Euclidean distance
def euclidean_distance(x, y):
    return np.linalg.norm(x - y)

# Extract features and find the enrolled image for each class
def extract_features_and_find_enrolled(dataloader, enrolled_images_path):
    features_list = []
    labels_list = []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            features = model(images)
            features = features.view(features.size(0), -1)
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.cpu().numpy())

    features_array = np.vstack(features_list)
    # features_list는 각 배치(batch)에서 추출된 feature 벡터의 리스트이며, 각 항목은 shape (batch_size, feature_dim)의 NumPy 배열입니다.
    # np.vstack는 이 리스트를 병합하여 하나의 2D 배열로 만듭니다:
    # 결과 shape: (num_images, feature_dim)
    labels_array = np.hstack(labels_list)

    enrolled_images = []
    for class_label in np.unique(labels_array):  # 한 클래스 당 연산
        class_indices = np.where(labels_array == class_label)[0]  # 현재 클래스(class_label)에 해당하는 이미지들의 인덱스를 가져옵니다.
        # 예: labels_array = [0, 1, 1, 2, 2, 2]에서 class_label = 1이면, class_indices = [1, 2]
        class_features = features_array[class_indices]

        mean_distances = []
        for i in range(len(class_indices)):
            distances = []
            for j in range(len(class_indices)):
                if i != j:
                    distances.append(euclidean_distance(class_features[i], class_features[j]))
            mean_distances.append(np.mean(distances))

        min_distance_index = np.argmin(mean_distances)
        enrolled_image_index = class_indices[min_distance_index]
        enrolled_images.append(enrolled_image_index)

        # Save the enrolled image
        src_image_path = dataset.image_paths[enrolled_image_index]
        shutil.copy(src_image_path, os.path.join(enrolled_images_path, os.path.basename(src_image_path)))
        print(f"Class {class_label} enrolled image saved: {src_image_path}")

    return features_array, labels_array, enrolled_images

# CSV 파일에 헤더 쓰기
with open(DISTANCE_CSV_PATH, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Match Type', 'Class Label', 'Distance'])

# Calculate the EER, ROC curve, and plot histograms
def calculate_eer_and_histograms(features, labels, enrolled_images):
    genuine_scores = []
    imposter_scores = []
    genuine_count = 0
    imposter_count = 0

    with open(DISTANCE_CSV_PATH, mode='a', newline='') as file:
        writer = csv.writer(file)


    # enrolled_indices_set = set(enrolled_images)  # 등록된 이미지들의 인덱스를 집합으로 저장

        for i, enrolled_index in enumerate(enrolled_images):
            enrolled_feature = features[enrolled_index]
            class_label = labels[enrolled_index]

            genuine_indices = np.where(labels == class_label)[0]
            for index in genuine_indices:
                if index != enrolled_index:
                    # genuine_scores.append(euclidean_distance(enrolled_feature, features[index]))
                    # genuine_count += 1
                    g_distance = euclidean_distance(enrolled_feature, features[index])
                    genuine_scores.append(g_distance)
                    genuine_count += 1
                    writer.writerow(['Genuine', class_label, g_distance])

            imposter_indices = np.where((labels != class_label) & (~np.isin(np.arange(len(labels)), enrolled_images)))[0]
            for index in imposter_indices:
                # imposter_scores.append(euclidean_distance(enrolled_feature, features[index]))
                # imposter_count += 1
                i_distance = euclidean_distance(enrolled_feature, features[index])
                imposter_scores.append(i_distance)
                imposter_count += 1
                writer.writerow(['Imposter', class_label, i_distance])

    print(f"Genuine Match Count: {genuine_count}, Imposter Match Count: {imposter_count}")

    # Check if the scores are calculated correctly
    print(f"Genuine Scores: {np.mean(genuine_scores)}, Imposter Scores: {np.mean(imposter_scores)}")

    y_true = np.array([0] * len(genuine_scores) + [1] * len(imposter_scores))
    y_scores = np.array(genuine_scores + imposter_scores)

    # Ensure y_scores is properly normalized or check its distribution
    print(f"Score Distribution: {y_scores.min()}, {y_scores.max()}")

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]

    # Debugging information
    print(f"EER: {eer}, Threshold: {eer_threshold}")

    # ... (remaining plotting code)

    # Plot ROC curve
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % auc(fpr, tpr))
    plt.plot([0, 1], [1, 0], color='black', lw=2, linestyle='--', label='EER line')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Acceptance Rate (FAR)')
    plt.ylabel('Genuine Acceptance Rate (GAR)')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    #plt.show()
    plt.savefig(ROC_CURVE_SAVE_PATH)
    plt.show()
    plt.close()


    # Plot histograms (Probability)
    plt.figure()
    plt.hist([genuine_scores, imposter_scores], bins=30, density=True, color=['blue', 'red'], alpha=0.7, label=['Genuine match', 'Imposter match'])
    plt.axvline(x=eer_threshold, color='gray', linestyle='--', label='Threshold')
    plt.xlabel('distance')
    plt.ylabel('Probability')
    plt.legend(loc='upper right')
    plt.title(f'EER = {eer*100:.4f}%')
    plt.savefig(HISTOGRAM_PROB_SAVE_PATH)
    plt.close()

    # Plot histograms (Frequency)
    plt.figure()
    plt.hist([genuine_scores, imposter_scores], bins=30, color=['blue', 'red'], alpha=0.7, label=['Genuine match', 'Imposter match'])
    plt.axvline(x=eer_threshold, color='gray', linestyle='--', label='Threshold')
    plt.xlabel('distance')
    plt.ylabel('Frequency')
    plt.legend(loc='upper right')
    plt.title(f'EER = {eer*100:.4f}%')
    plt.savefig(HISTOGRAM_FREQ_SAVE_PATH)
    plt.close()




    return eer_threshold

# Extract features and find enrolled images for db2
features, labels, enrolled_images = extract_features_and_find_enrolled(dataloader, ENROLLED_IMAGES_PATH)

# Calculate EER, ROC curve, and plot histograms
eer_threshold = calculate_eer_and_histograms(features, labels, enrolled_images)


