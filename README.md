# Flood Area Segmentation Using Machine Learning

A pixel-based flood segmentation project that compares **one supervised model (Random Forest)** and **three unsupervised/classical approaches (KNN, K-Means, and Gaussian Naive Bayes)** using Precision, Recall, F1-score, and IoU.

The project explores classical machine learning techniques, feature engineering, and teacher–student knowledge distillation to identify flooded regions in aerial and satellite-style images.

## Project Overview

Flood segmentation helps identify water-covered regions in images. Manually labelling every flooded pixel is time-consuming, especially when only a limited number of labelled images are available.

This project uses the Kaggle Flood Area Segmentation dataset containing 290 images to build lightweight pixel-level segmentation models.

The main objectives are:
- Develop a complete image preprocessing and segmentation pipeline.
- Extract 30 features for teacher models and 6 features for lightweight student models.
- Compare supervised and unsupervised learning approaches.
- Explore teacher–student knowledge distillation.
- Evaluate models using segmentation metrics, model size, and prediction speed.

## Models Used

| Model | Learning Approach | Description |
|---|---|---|
| Random Forest | Supervised | Ensemble-based pixel classification |
| K-Nearest Neighbours (KNN) | Supervised | Classifies pixels using neighbouring samples |
| Gaussian Naive Bayes | Supervised | Probabilistic pixel classification |
| K-Means | Unsupervised | Groups pixels based on feature similarity |

**Note:** KNN and Gaussian Naive Bayes are supervised algorithms in their standard implementations. K-Means is the only inherently unsupervised algorithm among these four. The project also explores unsupervised K-Means teacher–student clustering.

## Dataset

**Dataset:** [Kaggle Flood Area Segmentation](https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation)

Dataset details:

- Total images: 290
- Labelled images: 40
- Unlabelled images: 163
- Validation images: 29
- Test images: 58
- Image resolution: 256 × 256 pixels

The dataset was divided using a fixed random seed (42). Only the labelled training images were used to train supervised teachers.

## Methodology

### 1. Image Preprocessing
- Load images and convert BGR to RGB.
- Resize images to 256 × 256.
- Convert segmentation masks into binary masks.
- Use nearest-neighbour interpolation for mask resizing.

### 2. Feature Extraction

Two feature sets were designed.

**Teacher features (30 features):**
- RGB, HSV and Lab colour features.
- Gaussian-blurred colour features.
- Local mean and standard deviation.
- Sobel and Laplacian edge features.
- Gabor texture features.
- Row and column position features.

**Student features (6 features):**
- Saturation (S).
- Blurred Lab features at sigma 2.
- Local standard deviation.
- Row position.

### 3. Teacher–Student Learning

The project explores knowledge distillation to transfer information from larger teacher models to smaller student models.

- Train teacher models using 30 features.
- Generate pseudo-labels for training images.
- Train smaller student models using 6 features.
- Compare hard labels and soft labels.
- Experiment with different confidence thresholds.

### 4. Evaluation

Models are evaluated using:

- Precision
- Recall
- F1-score
- Intersection over Union (IoU)
- Teacher–student agreement
- Model compression ratio
- Prediction speed
- Adjusted Rand Index (ARI)
- Normalised Mutual Information (NMI)

## Results

### Best Supervised and Unsupervised Students

| Metric | Supervised (RF-T → RF-S) | Unsupervised (KM-T → KM-S) |
|---|---:|---:|
| Precision | 76.8% | Not reported |
| Recall | 78.3% | Not reported |
| F1-score | 77.55% | 74.69% |
| IoU | **63.33%** | **59.61%** |
| Compression Ratio | 344.4× | 2.6× |
| Speed-up | 3.0× | 4.9× |
| Efficiency Score (Z) | **71.86** | **68.66** |

*Results are from one run on the 58 test images. The supervised values for precision and recall correspond to the selected hard-label RF student.*

### Supervised Model Comparison

| Model | Precision | Recall | F1-score | IoU |
|---|---:|---:|---:|---:|
| KNN Teacher | 77.8% | 78.7% | 78.3% | 64.3% |
| Random Forest Teacher | 79.8% | 79.5% | **79.6%** | **66.1%** |
| Gaussian NB Teacher | 71.6% | 79.8% | 75.5% | 60.7% |

### Key Findings

- Random Forest achieved the highest supervised teacher performance with 66.1% IoU.
- The best supervised student achieved 63.33% IoU.
- The best distilled K-Means student achieved 59.61% IoU.
- Soft labels achieved 64.6% IoU compared with 63.3% using hard labels.
- Knowledge distillation improved performance in only 2 out of 9 supervised teacher–student combinations.
- The best Random Forest student was approximately 344 times smaller than its teacher.

## Technologies Used

- Python
- NumPy
- OpenCV
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Project Structure

```text
Flood-Area-Segmentation/
│
├── 2401CS80_MLProject.ipynb
├── 2401CS80_MLProject_Poster.pptx
├── 2401CS80_MLProject_Report.pdf
├── README.md
│
└── outputs/
```

*The dataset folder structure is illustrative; adjust it to match your actual repository.*

## How to Run

**1. Clone the repository**

```bash
git clone https://github.com/your-username/Flood-Area-Segmentation.git
```

**2. Navigate to the project directory**

```bash
cd Flood-Area-Segmentation
```

**3. Install dependencies**

```bash
pip install numpy opencv-python pandas matplotlib scikit-learn jupyter
```

**4. Open the Jupyter Notebook**

```bash
jupyter notebook
```

**5. Run the notebook**

Open `ML_Project_2401CS80.ipynb` and execute the cells in order.

Make sure the dataset is downloaded and its path matches the one configured in the notebook.

## Limitations

- Only 40 labelled images were available for supervised training.
- Experiments used one fixed data split and random seed.
- Pixel-level classification can produce isolated segmentation errors.
- No morphological post-processing or mask-cleaning techniques were applied.
- Handcrafted features may not capture all complex flood patterns.
- The models are experimental and are not suitable for independent real-world flood-response decisions.

## Future Improvements

- Increase the number of labelled training images.
- Apply morphological operations to improve segmentation masks.
- Experiment with additional feature combinations.
- Evaluate performance across multiple random seeds.
- Explore deep learning segmentation architectures.
- Improve generalisation across different environments and lighting conditions.

## Conclusion

This project demonstrates how classical machine learning models can be applied to flood-area segmentation using pixel-level feature extraction.

Random Forest achieved the best overall supervised performance, while K-Means provided a smaller and faster alternative with comparatively good segmentation results.

The experiments also show that knowledge distillation does not always improve student performance, particularly when the teacher's predictions are unreliable or the student has limited features.

The project highlights the potential of lightweight machine learning models for preliminary flood-area estimation when labelled data and computational resources are limited.

---

**Author:** Aditya Kumar Lal

**Project:** Flood Area Segmentation Using Machine Learning

**Dataset:** Kaggle Flood Area Segmentation
