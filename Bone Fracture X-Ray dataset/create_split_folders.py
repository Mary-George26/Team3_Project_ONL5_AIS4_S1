
import hashlib
import shutil
import pandas as pd

from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MANIFEST_FILE = BASE_DIR / "group_aware_split_manifest.csv"

OUTPUT_DIR = BASE_DIR / "Bone_Fracture_Group_Split"


# ============================================================
# 2. LOAD MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST_FILE)

required = [
    "path",
    "filename",
    "sha256",
    "class",
    "new_split",
    "source_group_id"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")


# ============================================================
# 3. VALIDATE BEFORE COPYING
# ============================================================

if df["path"].duplicated().any():
    raise ValueError("Duplicate source paths found.")

if df["sha256"].duplicated().any():
    raise ValueError("Duplicate image hashes found.")

if df["source_group_id"].isna().any():
    raise ValueError("Missing source group IDs.")

if df.groupby("source_group_id")["new_split"].nunique().max() > 1:
    raise ValueError("A group appears in multiple splits.")

missing_files = [
    path for path in df["path"]
    if not Path(path).is_file()
]

if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} source images are missing. "
        f"First missing path: {missing_files[0]}"
    )


# ============================================================
# 4. VERIFY SOURCE FILE HASHES
# ============================================================

def calculate_sha256(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)

    return sha.hexdigest()


for row in df.itertuples(index=False):

    actual_hash = calculate_sha256(Path(row.path))

    if actual_hash != row.sha256:
        raise ValueError(
            f"Hash mismatch: {row.filename}"
        )


# ============================================================
# 5. CREATE NEW SPLIT FOLDERS
# ============================================================

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output folder already exists: {OUTPUT_DIR}\n"
        "Rename or remove it before running again."
    )

for split in ["train", "val", "test"]:

    for category in ["fractured", "not fractured"]:

        (OUTPUT_DIR / split / category).mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 6. COPY IMAGES
# ============================================================

copied_records = []

for index, row in df.iterrows():

    source = Path(row["path"])

    split = row["new_split"]
    category = row["class"]

    # Unique filename to avoid collisions
    new_filename = (
        f"{row['sha256'][:12]}_{source.name}"
    )

    destination = (
        OUTPUT_DIR / split / category / new_filename
    )

    shutil.copy2(source, destination)

    copied_records.append({
        "new_split": split,
        "class": category,
        "filename": new_filename,
        "source_path": str(source),
        "new_path": str(destination),
        "sha256": row["sha256"],
        "source_group_id": row["source_group_id"]
    })


# ============================================================
# 7. SAVE NEW MANIFEST
# ============================================================

copied_df = pd.DataFrame(copied_records)

copied_df.to_csv(
    OUTPUT_DIR / "copied_dataset_manifest.csv",
    index=False
)


# ============================================================
# 8. FINAL VERIFICATION
# ============================================================

print("\n========== NEW DATASET CREATED ==========")

for split in ["train", "val", "test"]:

    print(f"\n{split.upper()}")

    for category in ["fractured", "not fractured"]:

        count = len(
            list(
                (OUTPUT_DIR / split / category).glob("*")
            )
        )

        print(f"{category}: {count}")


print("\nTotal copied:", len(copied_df))
print("Output folder:", OUTPUT_DIR)
print("Original dataset was not modified.")
