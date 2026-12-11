import os

# Directory containing the class folders
dataset_dir = "/data/Datasets/haa500_v1_1/dataset"
output_file = "/data/Datasets/haa500_v1_1/classInd.txt"

# List all folders (excluding non-directories)
class_names = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
class_names.sort()  # Sort alphabetically for consistency

# Write to output file
with open(output_file, "w") as f:
    for idx, class_name in enumerate(class_names):
        f.write(f"{idx} {class_name}\n")

print(f"Saved {len(class_names)} class names to: {output_file}")
