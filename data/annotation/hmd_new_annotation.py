import os
import csv
from collections import defaultdict

# Paths
split_dir = "/data/Datasets/hmd51/test_train_splits/testTrainMulti_7030_splits"
output_dir = "/data/Datasets/hmd51"
os.makedirs(output_dir, exist_ok=True)

# Dictionary to store labels mapped to integers
action_label_map = {}

# Group files by split number (1, 2, 3)
split_files = defaultdict(list)

# Get all split files and categorize them by split number
for filename in os.listdir(split_dir):
    if filename.endswith(".txt"):
        split_num = filename.split("test_split")[-1].split(".txt")[0]  # Extract split number
        split_files[split_num].append(filename)

# Process each split set (1, 2, 3)
for split_num, files in split_files.items():
    train_file = os.path.join(output_dir, f"train{split_num}.csv")
    val_file = os.path.join(output_dir, f"val{split_num}.csv")
    test_file = os.path.join(output_dir, f"test{split_num}.csv")

    with open(train_file, "w", newline="") as train_csv, \
         open(val_file, "w", newline="") as val_csv, \
         open(test_file, "w", newline="") as test_csv:

        train_writer = csv.writer(train_csv)
        val_writer = csv.writer(val_csv)
        test_writer = csv.writer(test_csv)

        # Write headers
        header = ["clip_name", "clip_path", "label", "label_original"]
        train_writer.writerow(header)
        val_writer.writerow(header)
        test_writer.writerow(header)

        # Process each file in the split
        for file in files:
            action_class = file.split("_test_split")[0]  # Extract action label from filename
            split_file_path = os.path.join(split_dir, file)

            with open(split_file_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue

                    clip_name_with_ext = parts[0]  # Full file name (e.g., April_09_brush_hair_u_nm_np1_ba_goo_0.avi)
                    clip_label = int(parts[1])  # 0 = val, 1 = train, 2 = test

                    clip_name = clip_name_with_ext.replace(".avi", "")  # Remove extension

                    # Assign label if not already mapped
                    if action_class not in action_label_map:
                        action_label_map[action_class] = len(action_label_map)

                    mapped_label = action_label_map[action_class]
                    clip_path = f"hmdb51/hmdb51_sta_unzip/{action_class}/{clip_name_with_ext}"

                    row = [clip_name, clip_path, mapped_label, action_class]

                    # Write to respective CSV file based on label
                    if clip_label == 0:
                       test_writer.writerow(row)
                    elif clip_label == 1:
                        train_writer.writerow(row)
                    elif clip_label == 2:
                       val_writer.writerow(row)

print("Dataset annotations created successfully!")
