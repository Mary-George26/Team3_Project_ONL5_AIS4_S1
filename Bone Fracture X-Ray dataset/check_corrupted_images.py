# ==============================
# check corrupted images
# ==============================
import os
import shutil
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False
datadir = "."
folders = ["train", "val", "test"]
corrupt_folder = os.path.join(datadir, "corrupt_images")
corrupt_images = []
for folder in folders:

    folder_path = os.path.join(datadir, folder)
    for root, dirs, files in os.walk(folder_path):

        for file in files:

            image_path = os.path.join(root, file)
            try:
                with Image.open(image_path) as img:
                    img.verify()
                with Image.open(image_path) as img:
                    img.load()

            except Exception as e:
                corrupt_images.append(image_path)
                print("Corrupted image:", image_path)
                relative_path = os.path.relpath(
                    image_path, datadir
                )
                destination = os.path.join(
                    corrupt_folder, relative_path
                )
                os.makedirs(
                    os.path.dirname(destination),
                    exist_ok=True
                )
                shutil.move(image_path, destination)


print("\nTotal corrupted images:", len(corrupt_images))
