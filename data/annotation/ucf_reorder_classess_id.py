input_path="/data/Datasets/ucf101/classInd.txt"
output_path="/data/Datasets/ucf101/classInd_reordered.txt"

with open(input_path, 'r') as infile, open(output_path, 'w') as outfile:
    for line in infile:
        # print(line.strip())
        parts = line.strip().split()
        if len(parts) >=2:
            index=int(parts[0])-1  # Convert to zero-based index
            label=" ".join(parts[1:])  # Join the rest of the parts as label
            outfile.write(f"{index} {label}\n")