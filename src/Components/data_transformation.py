import os
import sys
import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from dataclasses import dataclass

@dataclass
class DataTransformerConfig:
    preprocessor_file_path = os.path.join('artifacts', 'preprocessor.pkl')

class DataTransformer:
    def __init__(self):
        self.transformer_config = DataTransformerConfig()

    def get_data_transformer_object(self):
        try:
            skewed_cols = ['Study_Hours']
            numeric_cols = ['Age', 'Avg_Daily_Usage_Hours', 'Daily_Unlocks', 'Physical_Activity_Hours', 'Sleep_Hours_Per_Night']
            ordinal_cols = ['Stress_Level']
            nominal_cols = ['Gender', 'Academic_Level', 'Grouped_Platforms', 'Purpose_Of_Use', 'Grouped_Countries']

            skew_pipeline = Pipeline(steps=[
                ('transform', FunctionTransformer(np.log1p)),
                ('scaler', StandardScaler())
            ])

            numeric_pipeline = Pipeline(steps=[
                ('scaler', StandardScaler())
            ])

            ordinal_pipeline = Pipeline(steps=[
                ('ordinal_encoder', OrdinalEncoder(categories= [['Low', 'Medium', 'High', 'Very High']]))
            ])

            nominal_pipeline = Pipeline(steps=[
                ('one_encoder', OneHotEncoder(sparse_output= False, handle_unknown= 'ignore'))
            ])

            preprocessor = ColumnTransformer([
                ('Skew_Pipeline', skew_pipeline, skewed_cols),
                ('Numeric_Pipeline', numeric_pipeline, numeric_cols),
                ('Ordinal_Pipeline', ordinal_pipeline, ordinal_cols),
                ('Nominal_Pipeline', nominal_pipeline, nominal_cols)
            ], remainder='passthrough', verbose_feature_names_out= False)
            preprocessor.set_output(transform= 'pandas')

            return preprocessor
            
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformer(self, train_path, test_path):
        try:
            train_data = pd.read_csv(train_path)
            test_data = pd.read_csv(test_path)
            logging.info('Read train and test data')
            logging.info('Loading the preprocessor object')

            preprocessor = self.get_data_transformer_object()
            target_column_name = 'Mental_Health_Score'

            input_feature_train_df = train_data.drop(columns= [target_column_name])
            target_feature_train_df = train_data[target_column_name]

            input_feature_test_df = test_data.drop(columns= [target_column_name])
            target_feature_test_df = test_data[target_column_name]

            logging.info('Applying preprocessing on train and test data')

            X_train = preprocessor.fit_transform(input_feature_train_df)
            X_test = preprocessor.transform(input_feature_test_df)

            train_df = pd.concat([
                X_train, target_feature_train_df.reset_index(drop= True)
            ], axis=1)

            test_df = pd.concat([
                X_test, target_feature_test_df.reset_index(drop= True)
            ], axis= 1)

            logging.info('Saving preprocessor object')

            save_object(
                file_path = self.transformer_config.preprocessor_file_path,
                obj = preprocessor
            )

            return (
                train_df, test_df, self.transformer_config.preprocessor_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)
