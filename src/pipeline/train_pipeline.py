
import sys

from src.exception import CustomException
from src.logger import logging

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:

    def __init__(self):
        pass

    def start_data_ingestion(self):
        try:
            logging.info("Starting Data Ingestion")

            data_ingestion = DataIngestion()

            train_data_path, test_data_path = (
                data_ingestion.initiate_data_ingestion()
            )

            logging.info("Data Ingestion Completed")

            return train_data_path, test_data_path

        except Exception as e:
            raise CustomException(e, sys)

    def start_data_transformation(
        self, train_data_path, test_data_path
    ):
        try:
            logging.info("Starting Data Transformation")

            data_transformation = DataTransformation()

            train_arr, test_arr, _ = (
                data_transformation.initiate_data_transformation(
                    train_data_path,
                    test_data_path
                )
            )

            logging.info("Data Transformation Completed")

            return train_arr, test_arr

        except Exception as e:
            raise CustomException(e, sys)

    def start_model_trainer(self, train_arr, test_arr):
        try:
            logging.info("Starting Model Training")

            model_trainer = ModelTrainer()

            r2_score = model_trainer.initiate_model_trainer(
                train_arr, test_arr
            )

            logging.info("Model Training Completed")

            return r2_score

        except Exception as e:
            raise CustomException(e, sys)

    def run_pipeline(self):
        try:
            # Step 1: Data Ingestion
            train_data_path, test_data_path = (
                self.start_data_ingestion()
            )

            # Step 2: Data Transformation
            train_arr, test_arr = (
                self.start_data_transformation(
                    train_data_path,
                    test_data_path
                )
            )

            # Step 3: Model Training
            r2_score = self.start_model_trainer(
                train_arr, test_arr
            )

            return r2_score

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    train_pipeline = TrainPipeline()
    score = train_pipeline.run_pipeline()
    print("Model Training Completed. R2 Score:", score)
