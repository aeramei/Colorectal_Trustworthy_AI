from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


# Tissue class labels
CLASS_NAMES = [
    "ADI",
    "BACK",
    "DEB",
    "LYM",
    "MUC",
    "MUS",
    "NORM",
    "STR",
    "TUM"
]

# Map class names to numerical labels
CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}


class ColorectalDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        image_path = self.dataframe.iloc[index]["image_path"]
        label_name = self.dataframe.iloc[index]["label"]

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Convert class name to numerical label
        label = CLASS_TO_IDX[label_name]

        # Apply transformations
        if self.transform is not None:
            image = self.transform(image)

        return image, label