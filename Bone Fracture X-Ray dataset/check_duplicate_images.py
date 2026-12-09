import os
import hashlib
from collections import defaultdict
import pandas as pd

# duplicate images detection

datadir = "."

folders = ["train", "val", "test"]

image_extensions = (
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"
)

# Store images according to their hash
hash_groups = defaultdict(list)
total_images = 0

# scan all datasets

for folder in folders:

    folder_path = os.path.join(datadir, folder)

    if not os.path.exists(folder_path):
        print("Folder not found:", folder_path)
        continue

    for root, dirs, files in os.walk(folder_path):

        for file in files:

            if not file.lower().endswith(image_extensions):
                continue

            image_path = os.path.join(root, file)

            try:
                sha256 = hashlib.sha256()

                with open(image_path, "rb") as image:
                    for chunk in iter(
                        lambda: image.read(4096), b""
                    ):
                        sha256.update(chunk)

                image_hash = sha256.hexdigest()

                hash_groups[image_hash].append(image_path)

                total_images += 1

            except Exception as e:
                print("Error reading:", image_path)
                print(e)


# find duplicate groups

duplicate_groups = {
    image_hash: paths
    for image_hash, paths in hash_groups.items()
    if len(paths) > 1
}

unique_images = len(hash_groups)

duplicate_group_count = len(duplicate_groups)

extra_copies = sum(
    len(paths) - 1
    for paths in duplicate_groups.values()
)

# print summary

print("\n" + "=" * 60)
print("DUPLICATE IMAGES REPORT")
print("=" * 60)

print("Total images scanned:", total_images)

print("Unique images:", unique_images)

print("Duplicate groups:", duplicate_group_count)

print("Extra duplicate copies:", extra_copies)


# duplicate distribution

inside_train = 0
inside_val = 0
inside_test = 0

between_train_val = 0
between_train_test = 0
between_val_test = 0

across_all = 0

duplicate_records = []

for group_number, (image_hash, paths) in enumerate(
    duplicate_groups.items(), start=1
):

    locations = set()

    for path in paths:

        relative_path = os.path.relpath(path, datadir)

        dataset = relative_path.split(os.sep)[0]

        locations.add(dataset)

        duplicate_records.append({
            "Group": group_number,
            "Hash": image_hash,
            "Dataset": dataset,
            "Image Path": relative_path
        })

    if locations == {"train"}:
        inside_train += 1

    elif locations == {"val"}:
        inside_val += 1

    elif locations == {"test"}:
        inside_test += 1

    elif locations == {"train", "val"}:
        between_train_val += 1

    elif locations == {"train", "test"}:
        between_train_test += 1

    elif locations == {"val", "test"}:
        between_val_test += 1

    elif locations == {"train", "val", "test"}:
        across_all += 1


print("\nDuplicate groups distribution:")
print("Inside Train only:", inside_train)
print("Inside Validation only:", inside_val)
print("Inside Test only:", inside_test)
print("Between Train and Validation:", between_train_val)
print("Between Train and Test:", between_train_test)
print("Between Validation and Test:", between_val_test)
print("Across Train, Validation and Test:", across_all)


# save duplicate report

if duplicate_records:

    df = pd.DataFrame(duplicate_records)
    output_file = "duplicate_images_report.csv"
    df.to_csv(output_file, index=False)
    print("\nDuplicate details saved to:", output_file)

else:

    print("\nNo duplicate images found.")


print("\n" + "=" * 60)
print("DUPLICATE CHECK COMPLETED")
print("=" * 60)

# save output to text file

output_file = "duplicate_check_results.txt"
with open(output_file, "w", encoding="utf-8") as f:

    f.write("=" * 60 + "\n")
    f.write("DUPLICATE IMAGES REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(f"Total images scanned: {total_images}\n")
    f.write(f"Unique images: {unique_images}\n")
    f.write(f"Duplicate groups: {duplicate_group_count}\n")
    f.write(f"Extra duplicate copies: {extra_copies}\n")
    f.write("\nDuplicate groups distribution:\n")
    f.write(f"Inside Train only: {inside_train}\n")
    f.write(f"Inside Validation only: {inside_val}\n")
    f.write(f"Inside Test only: {inside_test}\n")
    f.write(f"Between Train and Validation: {between_train_val}\n")
    f.write(f"Between Train and Test: {between_train_test}\n")
    f.write(f"Between Validation and Test: {between_val_test}\n")
    f.write(f"Across Train, Validation and Test: {across_all}\n")
    f.write("\nNo duplicate images found.\n" if duplicate_group_count == 0 else "\nDuplicates detected.\n")
    f.write("\n" + "=" * 60 + "\n")
    f.write("DUPLICATE CHECK COMPLETED\n")
    f.write("=" * 60 + "\n")
print("\nResults saved successfully to:", output_file)