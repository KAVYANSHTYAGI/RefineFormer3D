"""BraTS conventions shared by preprocessing, training and evaluation."""

# Order of the four MRI channels in the preprocessed ``image.npy`` (matches imagesTr/*_000{0..3}).
MODALITIES = ("flair", "t1", "t1ce", "t2")

# Class indices of the (remapped) label volume.
CLASS_NAMES = {0: "Background", 1: "Edema", 2: "Non-enhancing tumor", 3: "Enhancing tumor"}
NUM_CLASSES = len(CLASS_NAMES)

# BraTS raw label 4 (enhancing tumour in the 2017/2018 convention) is folded into class 3.
RAW_ENHANCING_LABEL = 4

# Clinically evaluated regions as sets of class indices.
REGIONS = {"WT": (1, 2, 3), "TC": (2, 3), "ET": (3,)}

# Per-case file names of the preprocessed arrays.
IMAGE_FILE = "image.npy"
LABEL_FILE = "label.npy"
