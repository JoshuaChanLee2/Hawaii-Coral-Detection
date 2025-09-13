# Coral Bleaching Detection AI System

## Introduction

This project presents an AI-powered system for detecting and analyzing coral bleaching from satellite imagery, focusing on the coral reefs of Hawaii. The system leverages deep learning models to perform semantic segmentation, assess coral health, detect changes over time, and generate risk maps for environmental management and conservation efforts.

## Features

*   **Semantic Segmentation**: Identifies and segments coral reef areas from satellite images using U-Net and U-Net++ architectures.
*   **Health Estimation**: Assesses the health of coral reefs using a CNN-based regression model.
*   **Change Detection**: Detects temporal changes in coral reefs using a Siamese CNN to identify areas of significant change.
*   **Risk Mapping**: Generates comprehensive risk maps by integrating health status, change intensity, and other environmental factors.
*   **Data-driven Visualization**: Provides various visualization tools to display segmentation results, health heatmaps, and risk assessments.

## System Architecture

The core of the system is built upon several deep learning models:

*   **U-Net & U-Net++**: For semantic segmentation of coral reefs.
*   **CNN Regression Model**: For estimating the health of the segmented coral areas.
*   **Siamese CNN**: For detecting changes between satellite images taken at different times.

## Dataset

The dataset used for this project consists of high-resolution satellite imagery of Hawaiian coral reefs. The images were collected using the Google Earth Engine API, which provides access to a vast catalog of satellite imagery and geospatial datasets.

**Note:** Due to the terms of service of the data provider and the dynamic nature of the Google Earth Engine platform, the dataset cannot be redistributed directly. However, the scripts for data collection can be found in the `data/` directory, and the system can be adapted to use other sources of satellite imagery.

### References

*   **Allen Coral Atlas:** A global map of coral reefs. The data and related publications are available at [https://allencoralatlas.org/](https://allencoralatlas.org/).
    *   Hedley, J. D., et al. (2021). Allen Coral Atlas: Global-Scale Mapping of Coral Reefs Using PlanetScope Imagery. *Remote Sensing of Environment*, 271, 113099. [https://doi.org/10.1016/j.rse.2021.113099](https://doi.org/10.1016/j.rse.2021.113099)
*   **NOAA CoralNet:** A repository of coral reef survey images.
    *   Beijbom, O., et al. (2012). Automated Annotation of Coral Reef Survey Images. *CIPS Biosci*.

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd coral_bleaching_detection
    ```

2.  Create and activate a virtual environment (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The `scripts/` directory contains scripts to run the main components of the system.

### Training

To train a model, use the `train.py` script with the appropriate configuration file.

```bash
python scripts/train.py --config configs/training_config.yaml
```

### Inference

To run inference on new images, use the `run_inference.py` script.

```bash
python scripts/run_inference.py --config configs/inference_config.yaml --input_path /path/to/your/images
```

### Evaluation

To evaluate a trained model, use the `evaluate.py` script.

```bash
python scripts/evaluate.py --model_path /path/to/your/model.pth --data_path /path/to/your/test_data
```

## Folder Structure

```
├── configs/              # Configuration files for training, inference, etc.
├── data/                 # Scripts and utilities for data downloading and preparation.
├── experiments/          # Experiment tracking, analysis, and evaluation scripts.
├── inference/            # Scripts for real-time and offline inference.
├── models/               # Model definitions (U-Net, Siamese CNN, etc.).
├── scripts/              # Main scripts to run training, inference, and other tasks.
├── utils/                # Utility functions for losses, metrics, optimizers, etc.
└── visualization/        # Tools for visualizing results, including maps and plots.
```

## Results

The system generates several types of outputs:

*   **Segmentation Masks**: Images showing the segmented coral reef areas.
*   **Health Maps**: Heatmaps visualizing the estimated health of the coral reefs.
*   **Risk Maps**: Maps indicating areas at high risk of bleaching or degradation.
*   **Change Detection Maps**: Visualizations of significant changes between two time points.

## Future Work

*   Incorporate more environmental variables (e.g., sea surface temperature, water quality) into the risk assessment model.
*   Expand the dataset to include more geographic regions and a wider range of coral reef types.
*   Explore more advanced deep learning architectures for improved accuracy and efficiency.
*   Develop a web-based user interface for easier interaction with the system.
