#  Music Genre Classifier

A machine learning project that classifies music genres using audio features extracted from the GTZAN dataset. This project compares multiple ML algorithms and analyzes the impact of different audio segment lengths on classification accuracy.

##  Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Models](#models)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Contributing](#contributing)
- [License](#license)

##  Overview

This project implements and compares three different machine learning approaches for music genre classification:

- **Random Forest** with GridSearchCV hyperparameter tuning
- **XGBoost** with optimized parameters
- **Neural Network (MLP)** with Keras Tuner for architecture search

The models are trained on two versions of the dataset: one with **30-second** audio features and another with **3-second** features, allowing for analysis of how segment length affects classification performance.

##  Features

- **Multi-Model Comparison**: Evaluates Random Forest, XGBoost, and Neural Networks
- **Automated Hyperparameter Tuning**: Uses GridSearchCV and Keras Tuner for optimal performance
- **Dual Dataset Analysis**: Compares results between 3-second and 30-second audio segments
- **Feature Correlation Visualization**: Generates clustered heatmaps to analyze feature relationships
- **Comprehensive Evaluation**: Provides detailed accuracy metrics for all models

##  Dataset

The project uses the **GTZAN Music Genre Dataset**, which contains:

- 10 different music genres (blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock)
- Audio features extracted using librosa library including:
  - **MFCCs** (Mel-frequency cepstral coefficients)
  - **Spectral features** (centroid, bandwidth, rolloff)
  - **Chroma features**
  - **Zero crossing rate**
  - **RMS energy**
  - Statistical measures (mean and variance) for each feature

Two versions of extracted features are available:

- `features_30_sec.csv` - Features from full 30-second clips
- `features_3_sec.csv` - Features from 3-second segments

##  Models

### 1. Random Forest

- Ensemble learning method using decision trees
- Hyperparameters tuned: n_estimators, max_depth, min_samples_split
- Grid Search with 3-fold cross-validation

### 2. XGBoost

- Gradient boosting framework with high performance
- Optimized parameters: n_estimators, max_depth, learning_rate
- Multi-class log loss evaluation metric

### 3. Neural Network (MLP)

- Deep learning model built with TensorFlow/Keras
- Architecture optimized using Keras Tuner
- Dynamic layer configuration (1-3 hidden layers)
- Dropout regularization to prevent overfitting
- Adam optimizer with learning rate tuning

##  Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Setup

1. Clone the repository:

```bash
git clone https://github.com/yourusername/music-genre-classifier.git
cd music-genre-classifier
```

2. Install required dependencies using the included `requirements.txt`:

```bash
pip install -r requirements.txt
```

This will install all necessary packages:

- pandas
- numpy
- scikit-learn
- xgboost
- tensorflow
- keras-tuner
- seaborn
- matplotlib

##  Usage

### Quick Start

1. **Install dependencies** (if not already done):

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the main training script**:

   ```bash
   python main.py
   ```

3. **Generate visualizations** (optional):
   ```bash
   python heat_map.py
   ```

### Training Models

Run the main training script:

```bash
python main.py
```

This will:

1. Load both 3-second and 30-second feature datasets
2. Train Random Forest, XGBoost, and Neural Network models
3. Perform hyperparameter tuning for each model
4. Display accuracy results and best parameters
5. Save tuning results in the `tuner_dir/` folder

**Note**: The training process may take several minutes depending on your hardware.

### Generating Correlation Heatmaps

To visualize feature correlations:

```bash
python heat_map.py
```

This creates a clustered heatmap showing correlations between acoustic features, helping identify feature importance and redundancy.

##  Results

The project outputs:

- **Accuracy scores** for each model on both datasets
- **Best hyperparameters** found during tuning
- **Comparison tables** showing performance across different segment lengths
- **Correlation heatmaps** for feature analysis

Example output:

```
==============================
 FINAL COMPARISON
==============================

--- 30-sec features ---
Random Forest: 0.8500
XGBoost: 0.8650
Neural Network: 0.8750

--- 3-sec features ---
Random Forest: 0.7800
XGBoost: 0.7950
Neural Network: 0.8100
```

## 📁 Project Structure

```
Music Genre Classifier/
├── main.py                      # Main training and evaluation script
├── heat_map.py                  # Feature correlation visualization
├── requirements.txt             # Python package dependencies
├── features_30_sec.csv          # 30-second audio features dataset
├── features_3_sec.csv           # 3-second audio features dataset
├── tuner_dir/                   # Keras Tuner results
│   ├── gtzan_features_30_sec.csv/
│   │   ├── oracle.json
│   │   ├── tuner0.json
│   │   └── trial_*/             # Individual trial results
│   └── gtzan_features_3_sec.csv/
│       ├── oracle.json
│       ├── tuner0.json
│       └── trial_*/             # Individual trial results
└── README.md                    # Project documentation
```

##  Dependencies

- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms and utilities
- **xgboost** - Gradient boosting framework
- **tensorflow** - Deep learning framework
- **keras-tuner** - Hyperparameter tuning for Keras models
- **matplotlib** - Plotting and visualization
- **seaborn** - Statistical data visualization

##  Key Insights

- Neural networks generally achieve the highest accuracy
- 30-second features typically outperform 3-second features
- Feature engineering and selection significantly impact results
- Hyperparameter tuning is crucial for optimal performance

##  Contributing

Contributions are welcome! Here are some ways you can contribute:

- Add support for more ML algorithms (SVM, KNN, etc.)
- Implement cross-validation for neural networks
- Add feature importance analysis
- Improve visualization capabilities
- Optimize hyperparameter search spaces

Please feel free to submit pull requests or open issues for bugs and feature requests.

##  License

This project is open source and available under the [MIT License](LICENSE).

##  Acknowledgments

- GTZAN Dataset creators
- TensorFlow and scikit-learn communities
- Keras Tuner development team

---

**Note**: Make sure you have the required CSV files (`features_30_sec.csv` and `features_3_sec.csv`) before running the scripts. If you need to extract features from audio files, you may need additional preprocessing scripts using librosa.

For questions or support, please open an issue on GitHub.

