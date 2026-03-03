# Product Category Classification

Machine Learning project for automatic product category prediction based on product titles.

## Dataset
- File: `data/products.csv`
- Input: `Product Title`
- Target: `Category Label`

After cleaning and normalization:
- 35,096 records
- 10 product categories

## Installation
pip install -r requirements.txt

## Train model
python src/train_model.py

## Predict category
python src/predict_category.py

## Model
Linear SVM with TF-IDF features (~95% accuracy).
