# DataLabelingByAPI
# Base64 Image Labeling by OCR

This project provides a comprehensive solution for processing base64-encoded captcha images from JSON files, performing OCR recognition using NoCaptchaAI API, and organizing the results into a structured dataset perfect for machine learning training.

## 🎯 Main Features

- **🔄 Incremental Processing** - Only processes new files, preserves existing data
- **📦 Batch API Calls** - Processes multiple images at once for efficiency  
- **🎯 Target-Based Organization** - Groups images by their recognized labels
- **📊 Comprehensive CSV Mapping** - Tracks all images with metadata
- **🛡️ Error Handling & Retries** - Robust API communication
- **📝 Duplicate Handling** - Manages multiple images with same labels

## 📋 Requirements

- Python 3.7+
- `requests` library
- `pandas` library
- Valid NoCaptchaAI API key

## 🚀 Quick Start

### 1. Setup
```bash
# Install required packages
pip install requests pandas

# Update API key in Base64toLabeledImage.py
# Replace "YOUR_API_KEY" with your actual NoCaptchaAI API key
```

### 2. Prepare Your Data
- Place JSON files containing base64-encoded images in the `jsonFolder/` directory
- Each JSON file should contain an array of base64 strings

### 3. Run the Processor
```bash
python Base64toLabeledImage.py
```

### 4. Add More Data
- Add new JSON files to `jsonFolder/`
- Run the script again - only new files will be processed
- Existing data is preserved and extended

## 📁 Project Structure

```
project/
├── Base64toLabeledImage.py          # Main processing script
├── jsonFolder/                      # Place JSON files here
│   ├── cap_base64 (1).json
│   ├── cap_base64 (2).json
│   └── ...
├── organized_dataset/               # Output directory
│   ├── images/
│   │   ├── target_123/             # Images labeled as "123"
│   │   │   ├── 123.png
│   │   │   └── 123_1.png
│   │   ├── target_456/             # Images labeled as "456"
│   │   │   ├── 456.png
│   │   │   └── 456_1.png
│   │   └── ...
│   ├── complete_dataset.csv        # Main mapping file
│   └── processed_files.txt         # Tracks processed files
├── dist/                           # TFLite model directory
└── README.md                       # This file
```

## 📊 Output Format

### CSV Structure
The script generates a comprehensive CSV file (`complete_dataset.csv`) with the following columns:

| Column | Description | Example |
|--------|-------------|---------|
| `global_index` | Unique sequential ID across all images | `1, 2, 3, ...` |
| `target_label` | The 3-digit number recognized by OCR | `123, 456, 789` |
| `image_path` | Relative path to the saved image file | `images/target_123/123.png` |
| `index_on_webpage` | Position of image within the webpage | `1, 2, 3, ... 54` |

### Example CSV Output
```csv
global_index,target_label,image_path,index_on_webpage
1,123,images/target_123/123.png,1
2,456,images/target_456/456.png,2
3,789,images/target_789/789.png,3
...
```

## ⚙️ Configuration Options

You can customize the behavior by modifying these variables in `Base64toLabeledImage.py`:

```python
# API Configuration
API_KEY = "your_api_key_here"
BATCH_SIZE = 5                       # Images per API request
SLEEP_BETWEEN_REQUESTS = 1           # Seconds between requests
MAX_RETRIES = 3                      # Retry attempts for failed requests

# Organization Options
ORGANIZE_BY_TARGET = True            # Group images by label
CREATE_TARGET_FOLDERS = True         # Create separate folders per label
USE_LABEL_AS_FILENAME = True         # Use label as filename

# File Paths
JSON_FOLDER = "jsonFolder"           # Input directory
OUTPUT_DIR = "organized_dataset"     # Output directory
```

## 🔄 Incremental Processing

The script uses intelligent incremental processing:

1. **Tracks Processed Files** - Maintains a log of already processed JSON files
2. **Preserves Existing Data** - Never overwrites or deletes existing images
3. **Continues Global Index** - New images start from where you left off
4. **Efficient Processing** - Only processes truly new files

### Example Workflow
```bash
# First run: 54 images processed
python Base64toLabeledImage.py
# Result: global_index 1-54

# Add new JSON file to jsonFolder/
# Second run: 54 more images processed
python Base64toLabeledImage.py  
# Result: global_index 1-108 (preserved + new)
```

## 🎯 Use Cases

### Machine Learning Training
- **Perfect for supervised learning** - Each folder represents a class
- **Balanced dataset creation** - Easy to see label distribution
- **Training-ready structure** - Compatible with TensorFlow/Keras data generators

### Data Analysis
- **Quality control** - Identify OCR accuracy patterns
- **Dataset statistics** - Analyze label distribution
- **Data augmentation** - Use hidden images for additional training

### Scalable Data Collection
- **Continuous data addition** - Add new files anytime
- **No data loss** - All processing is incremental
- **Cost-effective** - Only pays for new API calls

## 🛠️ Troubleshooting

### Common Issues

**API Key Error:**
- Ensure your NoCaptchaAI API key is valid and has sufficient credits
- Check the API key format in the script

**Import Errors:**
```bash
pip install requests pandas
```

**No New Files Found:**
- Verify JSON files are in the `jsonFolder/` directory
- Check that files have `.json` extension
- Ensure files contain valid base64 image arrays

**Processing Errors:**
- Check internet connection for API calls
- Verify JSON file format (should be array of base64 strings)
- Review API response for error messages

### Performance Tips

- **Batch Size**: Increase `BATCH_SIZE` for faster processing (if API allows)
- **Sleep Time**: Reduce `SLEEP_BETWEEN_REQUESTS` for faster processing (be mindful of rate limits)
- **File Organization**: Use target-based organization for better ML training

## 📈 Dataset Statistics

The script provides real-time statistics during processing:
- Total images processed
- New images added
- Label distribution
- Processing time

## 🔒 Data Privacy

- All processing is done locally
- Images are saved locally in organized folders
- No data is stored on external servers (except for OCR API calls)
- CSV contains only file paths and labels

## 📝 License

This project is provided as-is for educational and practical use.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve this tool.

---

**Version:** 2.0  
**Last Updated:** 2024  
**Main Script:** `Base64toLabeledImage.py` 
