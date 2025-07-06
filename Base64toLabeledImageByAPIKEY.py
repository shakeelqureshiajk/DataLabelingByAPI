"""
===============================================================================
                    BASE64 TO LABELED IMAGE PROCESSOR
===============================================================================

DESCRIPTION:
    This script processes JSON files containing base64-encoded captcha images,
    sends them to NoCaptchaAI API for OCR recognition, and organizes the results
    into a structured dataset perfect for machine learning training.

FEATURES:
    ✅ Incremental Processing - Only processes new files, preserves existing data
    ✅ Batch API Calls - Processes multiple images at once for efficiency
    ✅ Target-Based Organization - Groups images by their recognized labels
    ✅ Comprehensive CSV Mapping - Tracks all images with metadata
    ✅ Error Handling & Retries - Robust API communication
    ✅ Duplicate Handling - Manages multiple images with same labels

USAGE INSTRUCTIONS:
    1. SETUP:
       - Install required packages: pip install requests pandas
       - Update API_KEY with your NoCaptchaAI API key
       - Place JSON files in the 'jsonFolder' directory
    
    2. RUN:
       - Execute: python Base64toLabeledImage.py
       - Script will automatically detect and process new files
       - Results saved to 'organized_dataset' directory
    
    3. ADD MORE DATA:
       - Add new JSON files to 'jsonFolder'
       - Run script again - only new files will be processed
       - Existing data is preserved and extended

OUTPUT STRUCTURE:
    organized_dataset/
    ├── images/
    │   ├── target_123/          # Images labeled as "123"
    │   │   ├── 123.png
    │   │   └── 123_1.png
    │   ├── target_456/          # Images labeled as "456"
    │   │   ├── 456.png
    │   │   └── 456_1.png
    │   └── ...
    ├── complete_dataset.csv     # Main mapping file
    └── processed_files.txt      # Tracks processed files

CSV FORMAT:
    global_index,target_label,image_path,index_on_webpage
    1,123,images/target_123/123.png,1
    2,456,images/target_456/456.png,2
    ...

CONFIGURATION OPTIONS:
    - BATCH_SIZE: Number of images per API request (default: 5)
    - ORGANIZE_BY_TARGET: Group images by label (default: True)
    - CREATE_TARGET_FOLDERS: Create separate folders per label (default: True)
    - USE_LABEL_AS_FILENAME: Use label as filename (default: True)

REQUIREMENTS:
    - Python 3.7+
    - requests library
    - pandas library
    - Valid NoCaptchaAI API key

AUTHOR: AI Assistant
VERSION: 1.0
LAST UPDATED: 2024
===============================================================================
"""

import requests
import os
import time
import json
import base64
import glob
import pandas as pd
from pathlib import Path

# === USER: Set these variables ===
API_KEY = "techbize1-958732dd-14ca-9c2a-70a2-43bc221b78ba"  # <-- Replace with your NoCaptchaAI API key
JSON_FOLDER = "jsonFolder"           # Folder containing JSON files
JSON_PATTERN = "*.json"              # Pattern to match JSON files
OUTPUT_DIR = "organized_dataset"      # Main output directory
IMAGES_DIR = "images"                # Subdirectory for all images
OUTPUT_CSV = "complete_dataset.csv"   # Single CSV with all results
PROCESSED_LOG = "processed_files.txt" # Log of already processed files
BATCH_SIZE = 7                      # Number of images to process per API request
SLEEP_BETWEEN_REQUESTS = 0.5           # Seconds to wait between requests
MAX_RETRIES = 3                      # Maximum number of retries for failed batches

# Organization options
ORGANIZE_BY_TARGET = True            # True: organize by label, False: keep original structure
CREATE_TARGET_FOLDERS = True         # Create separate folders for each target label
USE_LABEL_AS_FILENAME = True         # Use label as filename instead of index

def load_processed_files():
    """Load list of already processed files"""
    log_path = os.path.join(OUTPUT_DIR, PROCESSED_LOG)
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            return set(line.strip() for line in f.readlines())
    return set()

def save_processed_file(filename):
    """Mark a file as processed"""
    log_path = os.path.join(OUTPUT_DIR, PROCESSED_LOG)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(f"{filename}\n")

def get_next_global_index():
    """Get the next available global index from existing CSV"""
    csv_path = os.path.join(OUTPUT_DIR, OUTPUT_CSV)
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            return df['global_index'].max() + 1
        except:
            return 1
    return 1

def solve_captcha_batch(base64_images):
    """Send multiple images to API at once"""
    url = "https://api.nocaptchaai.com/createTask"
    payload = {
        "clientKey": API_KEY,
        "task": {
            "type": "ImageToTextTask",
            "images": base64_images,
            "numeric": True,
            "module": "morocco",
            "case": False,
            "maxLength": 3
        }
    }
    headers = {
        "Content-Type": "application/json"
    }
    
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(url, json=payload, headers=headers)
            if response.status_code == 200:
                result = response.json()
                labels = []
                if (
                    isinstance(result, dict)
                    and "solution" in result
                    and isinstance(result["solution"], dict)
                    and "text" in result["solution"]
                    and isinstance(result["solution"]["text"], list)
                ):
                    labels = result["solution"]["text"]
                return labels
            else:
                print(f"API Error {response.status_code}: {response.text}")
                if attempt < MAX_RETRIES - 1:
                    print(f"Retrying in {SLEEP_BETWEEN_REQUESTS} seconds... (attempt {attempt + 2}/{MAX_RETRIES})")
                    time.sleep(SLEEP_BETWEEN_REQUESTS)
                else:
                    print(f"Failed after {MAX_RETRIES} attempts")
                    return [""] * len(base64_images)
        except requests.exceptions.RequestException as e:
            print(f"Request Error: {e}")
            if attempt < MAX_RETRIES - 1:
                print(f"Retrying in {SLEEP_BETWEEN_REQUESTS} seconds... (attempt {attempt + 2}/{MAX_RETRIES})")
                time.sleep(SLEEP_BETWEEN_REQUESTS)
            else:
                return [""] * len(base64_images)
    
    return [""] * len(base64_images)

def save_base64_image(base64_str, filepath):
    """Save base64 image to file"""
    try:
        img_data = base64.b64decode(base64_str)
        with open(filepath, "wb") as f:
            f.write(img_data)
        return True
    except Exception as e:
        print(f"Failed to save image {filepath}: {e}")
        return False

def process_json_file(json_file_path, output_base_dir, csv_writer, global_counter, label_counts):
    """Process a single JSON file"""
    print(f"\nProcessing: {json_file_path}")
    
    # Read JSON file
    with open(json_file_path, "r", encoding="utf-8") as f:
        base64_images = json.load(f)
    
    if not base64_images:
        print(f"No images found in {json_file_path}")
        return global_counter, label_counts
    
    print(f"Found {len(base64_images)} images")
    
    # Process images in batches
    
    for batch_start in range(0, len(base64_images), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(base64_images))
        batch_images = base64_images[batch_start:batch_end]

        print(f"  Processing batch {batch_start//BATCH_SIZE + 1}: images {batch_start+1}-{batch_end}")

        # Get labels for this batch
        labels = solve_captcha_batch(batch_images)

        # Process each image in the batch
        for i, (base64_img, label) in enumerate(zip(batch_images, labels)):
            global_counter += 1
            local_idx = batch_start + i + 1

            if not label:
                label = "unlabeled"


            # --- Robust filename logic for repeated labels ---
            def get_next_filename(target_dir, label):
                # Only keep first 3 digits for label (if label is longer)
                base_label = str(label)[:3]
                # List all files in the target directory
                if not os.path.exists(target_dir):
                    return f"{base_label}.png"
                existing_files = os.listdir(target_dir)
                # Find all files matching the pattern: 123.png, 123_2.png, 123_3.png, etc.
                suffixes = [1]  # 1 means the base file (no suffix)
                for fname in existing_files:
                    if fname.startswith(base_label):
                        if fname == f"{base_label}.png":
                            suffixes.append(1)
                        else:
                            parts = fname.split("_")
                            if len(parts) == 2 and parts[1].endswith(".png"):
                                try:
                                    num = int(parts[1][:-4])
                                    suffixes.append(num)
                                except:
                                    pass
                # Next available suffix
                next_suffix = max(suffixes) + 1 if len(suffixes) > 1 else 2
                # If base file does not exist, use it
                if f"{base_label}.png" not in existing_files:
                    return f"{base_label}.png"
                # Otherwise, use next available suffix
                return f"{base_label}_{next_suffix}.png"

            if ORGANIZE_BY_TARGET and CREATE_TARGET_FOLDERS:
                target_dir = os.path.join(output_base_dir, IMAGES_DIR, f"target_{label}")
                os.makedirs(target_dir, exist_ok=True)
                filename = get_next_filename(target_dir, label)
                filepath = os.path.join(target_dir, filename)
            else:
                images_dir = os.path.join(output_base_dir, IMAGES_DIR)
                os.makedirs(images_dir, exist_ok=True)
                if USE_LABEL_AS_FILENAME:
                    filename = get_next_filename(images_dir, label)
                else:
                    filename = f"image_{global_counter:04d}.png"
                filepath = os.path.join(images_dir, filename)

            # Save image
            if save_base64_image(base64_img, filepath):
                print(f"    [{global_counter}] Saved {filepath} (label: {label})")

                # Write to CSV
                relative_path = os.path.relpath(filepath, output_base_dir)
                csv_writer.write(f"{global_counter},{label},{relative_path},{local_idx}\n")
            else:
                print(f"    [{global_counter}] Failed to save image")

        # Wait between batches
        if batch_end < len(base64_images):
            time.sleep(SLEEP_BETWEEN_REQUESTS)

    return global_counter, label_counts

def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load already processed files
    processed_files = load_processed_files()
    print(f"Already processed {len(processed_files)} files")
    
    # Find all JSON files
    json_pattern = os.path.join(JSON_FOLDER, JSON_PATTERN)
    all_json_files = glob.glob(json_pattern)
    
    # Filter out already processed files
    new_json_files = [f for f in all_json_files if f not in processed_files]
    
    if not new_json_files:
        print("No new JSON files to process!")
        return
    
    print(f"Found {len(new_json_files)} new JSON files to process:")
    for f in new_json_files:
        print(f"  - {f}")
    
    # Get starting global index
    global_counter = get_next_global_index()
    
    # Initialize persistent label counter
    label_counts = {}
    
    # Process new files
    csv_path = os.path.join(OUTPUT_DIR, OUTPUT_CSV)
    # Always append to CSV, but check for header and only write it if missing
    header = "global_index,target_label,image_path,index_on_webpage\n"
    file_exists = os.path.exists(csv_path)
    write_header = True
    if file_exists:
        with open(csv_path, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            if first_line.strip() == header.strip():
                write_header = False

    with open(csv_path, "a", encoding="utf-8") as csv_file:
        if write_header:
            csv_file.write(header)

        for json_file in new_json_files:
            global_counter, label_counts = process_json_file(json_file, OUTPUT_DIR, csv_file, global_counter, label_counts)
            save_processed_file(json_file)
    
    print(f"\nIncremental processing complete!")
    print(f"New images processed: {global_counter - get_next_global_index() + 1}")
    print(f"Total images in dataset: {global_counter}")
    print(f"Results saved to: {OUTPUT_DIR}/")
    print(f"CSV mapping: {csv_path}")

if __name__ == "__main__":
    main() 
