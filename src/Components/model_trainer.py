import os 
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

from dataclasses import dataclass

@dataclass
class ModelTrainConfig:
    trained_model_path: str = os.path.join('artifacts', 'model.pkl')

class ModelTrain:
    def __init__(self):
        self.model_trainer_config = ModelTrainConfig()

    def initiate_model_trainer(self, train_data, test_data):
        try:
            logging.info('Starting Random Forest Model Training')

            X_train = train_data.drop(columns= ['Mental_Health_Score'])
            y_train = train_data['Mental_Health_Score']
            X_test = test_data.drop(columns= ['Mental_Health_Score'])
            y_test = test_data['Mental_Health_Score']

            logging.info(f'X_train shape: {X_train.shape}')
            logging.info(f'X_test shape: {X_test.shape}')

            logging.info('Creating Random Forest Pipeline')
            rf_pipeline = Pipeline(steps=[
                ('random_forest', RandomForestRegressor(random_state= 42))
            ])

            logging.info('Training random forest model')
            rf_pipeline.fit(X_train, y_train)

            rf_cv_scores = cross_val_score(
                rf_pipeline,
                X_train,
                y_train,
                cv= 5,
                scoring= 'r2',
                n_jobs= -1
            )

            rf_cv_score = rf_cv_scores.mean()

            logging.info('Performing Hyperparameter tuning')
            param_grid = {
                'random_forest__n_estimators': [100, 200, 300],
                'random_forest__max_depth': [5, 10, 15],
                'random_forest__min_samples_split': [2, 5, 10],
                'random_forest__min_samples_leaf': [1, 2, 4]
            }

            random_search = RandomizedSearchCV(
                estimator= rf_pipeline,
                param_distributions= param_grid,
                n_iter= 10,
                cv= 5, 
                scoring= 'r2',
                random_state= 42,
                n_jobs= -1
            )

            logging.info('Starting RandomizedSearchCV')
            random_search.fit(X_train, y_train)

            tuned_pipeline = random_search.best_estimator_
            tuned_cv_score = random_search.best_score_

            logging.info('Comparing both models')

            if tuned_cv_score > rf_cv_score:
                best_model = tuned_pipeline
                selected_model = 'Tuned Random Forest'
            else:
                best_model = rf_pipeline
                selected_model = 'Normal Random Forest'

            logging.info(f'Selected Model : {selected_model}')

            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)

            train_mae = mean_absolute_error(y_train, y_train_pred)
            test_mae = mean_absolute_error(y_test, y_test_pred)

            train_mse = mean_squared_error(y_train, y_train_pred)
            test_mse = mean_squared_error(y_test, y_test_pred)

            save_object(
                file_path= self.model_trainer_config.trained_model_path,
                obj= best_model
            )
            logging.info('Model Trained successfully')

            return {
                "selected_model": selected_model,
                "test_r2": test_r2,
                "test_mse": test_mse,
                "test_mae": test_mae
            }
        
        except Exception as e:
            raise CustomException(e, sys)