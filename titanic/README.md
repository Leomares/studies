Solution to the Titanic Kaggle Problem. 

The pipeline proposed is based on the following feature engineering:
- KNN imputer on the numerical data, which filled the missing Age feature;
- Numerical features were scaled so that features evenly distributed around its mean received a normal scaler and right skewed ones were scaled using log1p;
- Non binary categorical data received one hot encoding. In order to reduce the sparsity of the preprocessed dataframe, values with low row count were binned together. Cabin and Name received this treatment.
