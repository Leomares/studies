import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

import numpy as np
import pandas as pd


class NumericalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self,numerical_features: list[str], knn_imputer_neighbors=5):
        self.numerical_features = numerical_features # expected input data columns

        self.columns_per_scaler = { # expected columns at output
            'standard': ['Age'],
            'log': ['Fare', 'FamilySize'],
            'none': ['Pclass', 'is_Age_missing']
        }
        self.output_columns = [col for cols in self.columns_per_scaler.values() for col in cols]
        self.scalers = {
            'standard': sklearn.preprocessing.StandardScaler(),
            'log': sklearn.preprocessing.FunctionTransformer(func=np.log1p, inverse_func=np.expm1)
        }
        self.knn_imputer_neighbors = knn_imputer_neighbors
        self.knn_imputer = sklearn.impute.KNNImputer(n_neighbors=self.knn_imputer_neighbors) # basically only used for Age
    
    def fit(self, X, y=None):
        X = X[self.numerical_features].copy()

        if 'Parch' not in X.columns or 'SibSp' not in X.columns:
            raise ValueError("Columns 'Parch' and 'SibSp' are required to compute 'FamilySize'.")
        X['FamilySize'] = X['SibSp'] + X['Parch'] + 1
        X.drop(['SibSp', 'Parch'], axis=1, inplace=True)

        self.knn_imputer.fit(X)

        for scaler_name, columns in self.columns_per_scaler.items():
            if scaler_name != 'none':
                if any(col not in X.columns for col in columns):
                    raise ValueError(f"Columns {columns} required for scaler '{scaler_name}' are missing from the input data.")
                self.scalers[scaler_name].fit(X[columns])

        return self

    def transform(self, X, y=None):
        X = X[self.numerical_features].copy()
        if 'Parch' not in X.columns or 'SibSp' not in X.columns:
            raise ValueError("Columns 'Parch' and 'SibSp' are required to compute 'FamilySize'.")
        X['FamilySize'] = X['SibSp'] + X['Parch'] + 1
        X.drop(columns=['SibSp', 'Parch'], inplace=True)
        X['Pclass'] = X['Pclass'].astype(int)

        is_age_missing = X['Age'].isna().astype(int)
        X[:] = self.knn_imputer.transform(X)
        X['is_Age_missing'] = is_age_missing.values

        for scaler_name, columns in self.columns_per_scaler.items():
            if any(col not in X.columns for col in columns):
                raise ValueError(f"Columns {columns} required for scaler '{scaler_name}' are missing from the input data.")
            if scaler_name != 'none':
                X[columns] = self.scalers[scaler_name].transform(X[columns])

        return X[self.output_columns]


class CategoricalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, categorical_features: list[str], relevant_cabin_threshold=20, relevant_title_threshold=10):
        self.categorical_features = categorical_features
        self.relevant_cabin_threshold = relevant_cabin_threshold
        self.relevant_cabins = ['D', 'E', 'B', 'C', 'Unknown'] # placeholder that will be updated inside fit method
        self.relevant_title_threshold = relevant_title_threshold
        self.relevant_titles = ['Mrs', 'Miss', 'Master', 'Dr', 'Mr', 'Rev']
        
        self.columns_per_encoder = {
            'one_hot': ['Embarked','CabinLetter','Title'],
            'ordinal': ['Sex']
        }
        self.output_columns = [col for cols in self.columns_per_encoder.values() for col in cols]
        self.encoders = {
            'one_hot': sklearn.preprocessing.OneHotEncoder(handle_unknown='ignore', sparse_output=False),
            'ordinal': sklearn.preprocessing.OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-50)
        }

    def _extract_cabin_letter(self,cabin: str) -> str:
        if not isinstance(cabin, str) or cabin.strip() == '':
            return 'Unknown'
        else:
            return cabin[0]


    def _extract_title(self, name: str) -> str:
        if not isinstance(name, str) or name.strip() == '':
            return 'Unknown'
        
        parts = name.split(',')
        if len(parts) < 2:
            return 'Unknown'
        title = parts[1].split('. ')[0]
        return title

    def fit(self, X, y=None):
        X = X[self.categorical_features].copy()
        if y is not None:
            X['Survived'] = y
            X['CabinLetter'] = X['Cabin'].apply(self._extract_cabin_letter)
            cabin_groups = X.groupby('CabinLetter')['Survived'].agg(['mean', 'count']).sort_values(by='mean', ascending=False)
            self.relevant_cabins = cabin_groups[cabin_groups['count'] > self.relevant_cabin_threshold].index.tolist()
            X['Title'] = X['Name'].apply(self._extract_title)
            title_groups = X.groupby('Title')['Survived'].agg(['mean', 'count']).sort_values(by='mean', ascending=False)
            self.relevant_titles = title_groups[title_groups['count'] > self.relevant_title_threshold].index.tolist()

        X['CabinLetter'] = X['Cabin'].apply(self._extract_cabin_letter)
        X['CabinLetter'] = X['CabinLetter'].apply(lambda x: x if x in self.relevant_cabins else 'Other')
        X['Title'] = X['Name'].apply(self._extract_title)
        X['Title'] = X['Title'].apply(lambda x: x if x in self.relevant_titles else 'Other')

        for encoder_name, columns in self.columns_per_encoder.items():
            if any(col not in X.columns for col in columns):
                raise ValueError(f"Columns {columns} required for encoder '{encoder_name}' are missing from the input data.")
            if encoder_name != 'none':
                self.encoders[encoder_name].fit(X[columns])

        return self

    def transform(self, X):
        X = X[self.categorical_features].copy()
        X['CabinLetter'] = X['Cabin'].apply(self._extract_cabin_letter)
        X['CabinLetter'] = X['CabinLetter'].apply(lambda x: x if x in self.relevant_cabins else 'Other')
        X['Title'] = X['Name'].apply(self._extract_title)
        X['Title'] = X['Title'].apply(lambda x: x if x in self.relevant_titles else 'Other')

        encoded_parts = []
        for encoder_name, columns in self.columns_per_encoder.items():
            if any(col not in X.columns for col in columns):
                raise ValueError(f"Columns {columns} required for encoder '{encoder_name}' are missing from the input data.")
            if encoder_name != 'none':
                encoded_cols = self.encoders[encoder_name].transform(X[columns])
                encoded_col_names = self.encoders[encoder_name].get_feature_names_out(columns)
                encoded_parts.append(pd.DataFrame(encoded_cols, columns=encoded_col_names, index=X.index))

        if not encoded_parts:
            return pd.DataFrame(index=X.index)

        return pd.concat(encoded_parts, axis=1)


def build_pipeline(numerical_features: list[str], categorical_features: list[str], classifier, knn_imputer_neighbors=20, relevant_cabin_threshold=50, relevant_title_threshold=50):
    preprocessor = ColumnTransformer(transformers=[
        ('num', NumericalPreprocessor(numerical_features, knn_imputer_neighbors=knn_imputer_neighbors), numerical_features),
        ('cat', CategoricalPreprocessor(categorical_features, relevant_cabin_threshold=relevant_cabin_threshold, relevant_title_threshold=relevant_title_threshold), categorical_features)
    ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])
    return pipeline