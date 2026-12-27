from src.Components.data_ingestion import DataIngestion
from src.Components.data_transformation import DataTransformer
from src.Components.model_trainer import ModelTrain

data_ingestion = DataIngestion()
train_data, test_data = data_ingestion.initiate_data_ingestion()

data_transformer = DataTransformer()
train_df, test_df, _ = data_transformer.initiate_data_transformer(train_data, test_data)

model_trainer = ModelTrain()
print(model_trainer.initiate_model_trainer(train_df, test_df))