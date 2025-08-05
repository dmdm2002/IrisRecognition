import os
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import PIL.Image as Image
import glob
from data.transform import get_transform


class IrisDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        id_folders = self._load_ids(root_dir)
        
        self.images = self._load_images(id_folders)

    def _load_ids(self, path):
        return glob.glob(f"{path}/*")

    def _load_images(self, paths):
        if paths is None:
            print(f"Path is None [Path: {paths}]")
            return []

        images = []
        for idx, path in enumerate(paths):
            id_images = glob.glob(f"{path}/*")
            images += [[img_path, idx] for img_path in id_images]

        return images
    
    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_path, label = self.images[index]
        img_name = os.path.basename(img_path)
        image = self.transform(Image.open(img_path).convert('RGB'))

        return image, label, img_name


def get_loader(train, image_size, batch_size, path):
    dataset = IrisDataset(path, transform=get_transform(train, image_size))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=train)

    return dataloader