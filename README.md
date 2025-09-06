# Iris Dataset Classifier

This project demonstrates data exploration, feature engineering, and classification on the famous Iris dataset using Random Forest and K-Nearest Neighbors (KNN).

## Project Structure
- `IrisDataset_Cleaned.ipynb`: Interactive Jupyter notebook with explanations and visualizations.
- `iris_classifier.py`: Python script version of the workflow, structured for reuse.
- `requirements.txt`: Required dependencies.
- `.gitignore`: Git ignore rules for cleanliness.

## Installation
1. Clone this repository or download the files.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
### Run Notebook
Open `IrisDataset_Cleaned.ipynb` in Jupyter Notebook or JupyterLab.

### Run Python Script
```bash
python iris_classifier.py
```

This will:
- Explore the dataset visually.
- Train a Random Forest classifier.
- Train a KNN classifier (with scaling).
- Add engineered features (sepal/ petal area) and retrain models.

## Requirements
- Python 3.8+
- See `requirements.txt` for libraries.

## License
This project is for educational purposes.
