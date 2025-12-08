import json
import csv
import os
from pathlib import Path

def simple_json_to_csv(json_folder, existing_csv_path, output_csv_path):
    """
    Simple version that manually handles CSV reading to avoid delimiter issues.
    """
    # First, read the existing CSV to understand its structure
    with open(existing_csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Extract header and image names
    header_line = lines[0].strip()
    image_names = []
    
    for line in lines[1:]:  # Skip header
        parts = line.strip().split('\t') if '\t' in line else line.strip().split(',')
        if parts:  # Only add if line is not empty
            image_names.append(parts[0])
    
    print(f"Found {len(image_names)} images in CSV")
    print(f"Header: {header_line}")
    
    # Parse header to get categories
    categories = header_line.split('\t') if '\t' in header_line else header_line.split(',')
    image_column = categories[0]
    category_columns = categories[1:]
    
    print(f"Image column: {image_column}")
    print(f"Categories: {category_columns}")
    
    # Collect labels from all JSON files
    all_labels = {}
    json_folder_path = Path(json_folder)
    
    for json_file in json_folder_path.glob("*.json"):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'annotations' in data:
            for image_name_with_ext, label in data['annotations'].items():
                # remove file extension to match CSV image names
                image_name_without_ext = Path(image_name_with_ext).stem
                all_labels[image_name_without_ext] = label
    
    print(f"Found labels for {len(all_labels)} images in JSON files")

    # check matching images
    matched_count = sum(1 for name in image_names if name in all_labels)
    print(f"Successfully matched {matched_count}/{len(image_names)} images between CSV and JSON")

    if matched_count < len(image_names):
        unmatched = [name for name in image_names if name not in all_labels]
        print(f"Warning: {len(unmatched)} images in CSV have no matching JSON labels")
        
    # Write new CSV file
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        # Use the same delimiter as input
        delimiter = '\t' if '\t' in header_line else ','
        writer = csv.writer(csvfile, delimiter=delimiter)
        
        # Write header
        writer.writerow(categories)
        
        # Write data - only for matched images
        written_count = 0
        for image_name in image_names:
            if image_name in all_labels:
                assigned_label = all_labels[image_name]
                row = [image_name]
                # One-hot encoding
                for category in category_columns:
                    row.append(1 if category == assigned_label else 0)
                writer.writerow(row)
                written_count += 1
            else:
                print(f"Warning: No label for {image_name}, skipping this row")
                # Do not write this row, just skip
    
    print(f"Written {written_count} rows to output CSV")
    
    print(f"Completed! Output saved to {output_csv_path}")

# Use the simple version
if __name__ == "__main__":
    simple_json_to_csv("images_tr", "multilabel_copy.csv", "new_labels.csv")