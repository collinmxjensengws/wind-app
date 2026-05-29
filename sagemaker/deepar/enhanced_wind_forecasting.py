"""
Enhanced Wind Forecasting using SageMaker DeepAR
Provides 24-72 hour wind predictions with uncertainty quantification
"""

import boto3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import sagemaker
from sagemaker import get_execution_role
from sagemaker.amazon.amazon_estimator import get_image_uri
import io

class EnhancedWindForecaster:
    def __init__(self):
        self.sagemaker_session = sagemaker.Session()
        self.role = get_execution_role()
        self.bucket = f'wind-sagemaker-{self.sagemaker_session.account_id()}'
        self.region = boto3.Session().region_name
        self.s3_client = boto3.client('s3')

        # Create bucket if it doesn't exist
        try:
            self.s3_client.create_bucket(Bucket=self.bucket)
        except:
            pass  # Bucket might already exist

    def prepare_training_data(self, station_data):
        """
        Prepare time series data for DeepAR training
        Format: JSON Lines with start time, target values, and dynamic features
        """
        training_data = []

        for station_id, data in station_data.items():
            # Each station becomes a time series
            time_series = {
                "start": data['start_time'].isoformat(),
                "target": data['wind_speeds'],  # Historical wind speeds
                "cat": [station_id],  # Categorical feature (station ID)
                "dynamic_feat": [
                    data['wind_directions'],  # Wind direction as dynamic feature
                    data['temperatures'],     # Temperature
                    data['pressures'],        # Barometric pressure
                    data['elevations']        # Elevation (static but formatted as dynamic)
                ]
            }
            training_data.append(time_series)

        return training_data

    def create_deepar_estimator(self):
        """Create and configure DeepAR estimator"""
        image_uri = get_image_uri(self.region, 'forecasting-deepar', 'latest')

        estimator = sagemaker.estimator.Estimator(
            image_uri=image_uri,
            role=self.role,
            instance_count=1,
            instance_type='ml.m5.2xlarge',  # Suitable for DeepAR training
            output_path=f's3://{self.bucket}/deepar-output',
            sagemaker_session=self.sagemaker_session
        )

        # DeepAR hyperparameters optimized for wind forecasting
        estimator.set_hyperparameters(
            time_freq='H',  # Hourly data
            epochs=100,
            early_stopping_patience=10,
            mini_batch_size=32,
            learning_rate=0.001,
            context_length=168,  # 1 week of context (168 hours)
            prediction_length=72,  # Predict 72 hours ahead (3 days)
            num_cells=40,
            num_layers=3,
            likelihood='gaussian',  # Good for wind speed (continuous values)
            dropout_rate=0.1,
            cardinality=[200],  # Max number of stations
            embedding_dimension=[50]  # Embedding size for station IDs
        )

        return estimator

    def upload_data_to_s3(self, data, key):
        """Upload training data to S3"""
        json_data = '\n'.join([json.dumps(record) for record in data])

        self.s3_client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=json_data,
            ContentType='application/json'
        )

        return f's3://{self.bucket}/{key}'

    def train_model(self, training_data, validation_data=None):
        """Train the DeepAR model"""
        # Upload data to S3
        train_s3_path = self.upload_data_to_s3(training_data, 'deepar/train/train.json')

        # Create data channels
        train_channel = sagemaker.inputs.TrainingInput(
            s3_data=train_s3_path,
            content_type='application/json'
        )

        data_channels = {'train': train_channel}

        if validation_data:
            val_s3_path = self.upload_data_to_s3(validation_data, 'deepar/validation/validation.json')
            val_channel = sagemaker.inputs.TrainingInput(
                s3_data=val_s3_path,
                content_type='application/json'
            )
            data_channels['test'] = val_channel

        # Create estimator and train
        estimator = self.create_deepar_estimator()
        estimator.fit(data_channels)

        return estimator

    def deploy_model(self, estimator):
        """Deploy trained model to real-time endpoint"""
        predictor = estimator.deploy(
            initial_instance_count=1,
            instance_type='ml.m5.large',  # Cost-effective for inference
            endpoint_name=f'wind-forecasting-{datetime.now().strftime("%Y%m%d%H%M%S")}'
        )

        return predictor

    def predict_wind(self, predictor, station_data, num_samples=100):
        """
        Generate wind predictions with uncertainty quantification
        """
        # Prepare input data for prediction
        instances = []
        for station_id, data in station_data.items():
            instance = {
                "start": data['start_time'].isoformat(),
                "target": data['recent_wind_speeds'][-168:],  # Last week of data
                "cat": [station_id],
                "dynamic_feat": [
                    data['recent_wind_directions'][-168:],
                    data['recent_temperatures'][-168:],
                    data['recent_pressures'][-168:],
                    data['recent_elevations'][-168:]
                ]
            }
            instances.append(instance)

        # Configure prediction parameters
        configuration = {
            "num_samples": num_samples,
            "output_types": ["mean", "quantiles", "samples"],
            "quantiles": ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
        }

        # Make prediction
        response = predictor.predict({
            "instances": instances,
            "configuration": configuration
        })

        return self.parse_predictions(response, station_data.keys())

    def parse_predictions(self, response, station_ids):
        """Parse DeepAR predictions into usable format"""
        predictions = {}

        for i, station_id in enumerate(station_ids):
            station_pred = response['predictions'][i]

            predictions[station_id] = {
                'mean_forecast': station_pred['mean'],
                'quantile_forecasts': {
                    q: values for q, values in station_pred['quantiles'].items()
                },
                'confidence_intervals': {
                    '80%': {
                        'lower': station_pred['quantiles']['0.1'],
                        'upper': station_pred['quantiles']['0.9']
                    },
                    '60%': {
                        'lower': station_pred['quantiles']['0.2'],
                        'upper': station_pred['quantiles']['0.8']
                    }
                },
                'forecast_horizon_hours': 72
            }

        return predictions

def generate_sample_station_data():
    """Generate sample data for testing (replace with real data pipeline)"""
    station_data = {}

    # Sample data for key stations
    stations = [
        {'id': 'utah_lake_1', 'lat': 40.1189, 'lon': -111.8854},
        {'id': 'deer_creek_1', 'lat': 40.4109, 'lon': -111.5214},
        {'id': 'slc_airport', 'lat': 40.7608, 'lon': -111.8910}
    ]

    for station in stations:
        # Generate 30 days of hourly data
        start_time = datetime.now() - timedelta(days=30)
        hours = 30 * 24  # 720 hours

        # Simulate wind patterns with some seasonality and noise
        base_wind = 5 + 3 * np.sin(np.linspace(0, 4*np.pi, hours))  # Seasonal pattern
        noise = np.random.normal(0, 1, hours)
        wind_speeds = np.maximum(0, base_wind + noise)  # Ensure non-negative

        # Simulate other meteorological features
        wind_directions = np.random.uniform(0, 360, hours)
        temperatures = 20 + 10 * np.sin(np.linspace(0, 4*np.pi, hours)) + np.random.normal(0, 2, hours)
        pressures = 1013 + np.random.normal(0, 5, hours)
        elevations = [4200] * hours  # Static elevation for Utah

        station_data[station['id']] = {
            'start_time': start_time,
            'wind_speeds': wind_speeds.tolist(),
            'wind_directions': wind_directions.tolist(),
            'temperatures': temperatures.tolist(),
            'pressures': pressures.tolist(),
            'elevations': elevations,
            'recent_wind_speeds': wind_speeds.tolist(),
            'recent_wind_directions': wind_directions.tolist(),
            'recent_temperatures': temperatures.tolist(),
            'recent_pressures': pressures.tolist(),
            'recent_elevations': elevations
        }

    return station_data

if __name__ == "__main__":
    # Example usage
    forecaster = EnhancedWindForecaster()

    # Generate sample data (replace with real data pipeline)
    station_data = generate_sample_station_data()

    # Prepare training data
    training_data = forecaster.prepare_training_data(station_data)

    print(f"Prepared training data for {len(training_data)} stations")
    print("Sample record:", json.dumps(training_data[0], indent=2))

    # Train model (uncomment when ready)
    # estimator = forecaster.train_model(training_data)
    # predictor = forecaster.deploy_model(estimator)

    # Make predictions (uncomment when model is deployed)
    # predictions = forecaster.predict_wind(predictor, station_data)
    # print("Predictions:", predictions)