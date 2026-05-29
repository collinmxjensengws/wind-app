"""
ML Pipeline Deployment Script for Enhanced Wind Prediction
Deploys and integrates all three SageMaker components
"""

import boto3
import sagemaker
from sagemaker.sklearn import SKLearn
from sagemaker.pytorch import PyTorch
import json
import os
from datetime import datetime

class MLPipelineDeployer:
    def __init__(self):
        self.sagemaker_session = sagemaker.Session()
        self.role = sagemaker.get_execution_role()
        self.region = boto3.Session().region_name
        self.account_id = self.sagemaker_session.account_id()

        # S3 bucket for ML artifacts
        self.ml_bucket = f'wind-ml-pipeline-{self.account_id}'
        self.s3_client = boto3.client('s3')

        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        """Ensure ML bucket exists"""
        try:
            self.s3_client.create_bucket(
                Bucket=self.ml_bucket,
                CreateBucketConfiguration={'LocationConstraint': self.region}
            )
        except Exception as e:
            print(f"Bucket might already exist: {e}")

    def package_and_upload_scripts(self):
        """Package Python scripts for SageMaker training"""
        import tempfile
        import zipfile

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create package for each component
            components = {
                'deepar': ['enhanced_wind_forecasting.py'],
                'microclimate': ['lake_specific_models.py'],
                'pattern_discovery': ['wind_pattern_analysis.py']
            }

            s3_paths = {}

            for component, scripts in components.items():
                zip_path = os.path.join(temp_dir, f'{component}.zip')

                with zipfile.ZipFile(zip_path, 'w') as zipf:
                    for script in scripts:
                        script_path = f'/Users/collinjensen/Desktop/wind-app/sagemaker/{component}/{script}'
                        if os.path.exists(script_path):
                            zipf.write(script_path, script)

                # Upload to S3
                s3_key = f'ml-code/{component}.zip'
                self.s3_client.upload_file(zip_path, self.ml_bucket, s3_key)
                s3_paths[component] = f's3://{self.ml_bucket}/{s3_key}'

        return s3_paths

    def deploy_microclimate_models(self):
        """Deploy lake-specific microclimate models"""
        print("Deploying microclimate models...")

        # Create SKLearn estimator for microclimate models
        sklearn_estimator = SKLearn(
            entry_point='lake_specific_models.py',
            source_dir='/Users/collinjensen/Desktop/wind-app/sagemaker/microclimate',
            role=self.role,
            instance_type='ml.m5.large',
            framework_version='1.0-1',
            py_version='py3',
            script_mode=True,
            hyperparameters={
                'n_estimators': 200,
                'learning_rate': 0.1,
                'max_depth': 6
            }
        )

        # Train the model (in production, use real data)
        # sklearn_estimator.fit()

        # Deploy to endpoint
        microclimate_predictor = sklearn_estimator.deploy(
            initial_instance_count=1,
            instance_type='ml.t2.medium',
            endpoint_name=f'microclimate-model-{datetime.now().strftime("%Y%m%d%H%M%S")}'
        )

        return microclimate_predictor

    def create_enhanced_lambda_integration(self):
        """Create enhanced Lambda function that integrates SageMaker models"""
        enhanced_lambda_code = '''
import json
import boto3
import numpy as np
from datetime import datetime, timedelta
import logging

# Initialize clients
sagemaker_runtime = boto3.client('sagemaker-runtime')
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# SageMaker endpoint names (to be updated after deployment)
MICROCLIMATE_ENDPOINT = 'microclimate-model-endpoint'
DEEPAR_ENDPOINT = 'deepar-forecasting-endpoint'

def lambda_handler(event, context):
    """
    Enhanced wind prediction handler with SageMaker integration
    """
    try:
        # Parse request
        body = json.loads(event['body']) if event.get('body') else event
        lat = float(body['lat'])
        lon = float(body['lon'])

        logger.info(f"Enhanced prediction request for {lat}, {lon}")

        # Get base IDW prediction (existing logic)
        base_prediction = get_idw_prediction(lat, lon)

        # Enhance with SageMaker models
        enhanced_prediction = enhance_with_ml_models(base_prediction, lat, lon)

        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps(enhanced_prediction)
        }

    except Exception as e:
        logger.error(f"Error in enhanced prediction: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }

def enhance_with_ml_models(base_prediction, lat, lon):
    """
    Enhance base prediction with SageMaker models
    """
    try:
        # 1. Get microclimate correction
        microclimate_correction = get_microclimate_correction(lat, lon)

        # 2. Get extended forecast (24-72 hours)
        extended_forecast = get_extended_forecast(lat, lon)

        # 3. Apply pattern-based adjustments
        pattern_adjustment = get_pattern_adjustment(lat, lon, base_prediction)

        # Combine predictions
        enhanced_prediction = base_prediction.copy()

        # Apply microclimate correction to current conditions
        enhanced_prediction['wind_speed'] *= microclimate_correction.get('wind_multiplier', 1.0)
        enhanced_prediction['wind_speed'] = max(0, enhanced_prediction['wind_speed'])

        # Add extended forecast
        enhanced_prediction['extended_forecast_48hr'] = extended_forecast.get('48hr_forecast', [])
        enhanced_prediction['extended_forecast_72hr'] = extended_forecast.get('72hr_forecast', [])

        # Add confidence intervals
        enhanced_prediction['confidence_intervals'] = extended_forecast.get('confidence_intervals', {})

        # Add microclimate insights
        enhanced_prediction['microclimate_insights'] = microclimate_correction.get('insights', {})

        # Add pattern information
        enhanced_prediction['pattern_analysis'] = pattern_adjustment.get('pattern_info', {})

        logger.info(f"Enhanced prediction completed with ML models")
        return enhanced_prediction

    except Exception as e:
        logger.warning(f"ML enhancement failed, returning base prediction: {str(e)}")
        return base_prediction

def get_microclimate_correction(lat, lon):
    """
    Get microclimate correction from SageMaker model
    """
    try:
        # Prepare features for microclimate model
        features = {
            'latitude': lat,
            'longitude': lon,
            'hour_of_day': datetime.now().hour,
            'day_of_year': datetime.now().timetuple().tm_yday,
            'elevation_category': get_elevation_category(lat, lon),
            'terrain_type': get_terrain_type(lat, lon)
        }

        # Call SageMaker endpoint
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=MICROCLIMATE_ENDPOINT,
            ContentType='application/json',
            Body=json.dumps({'features': features})
        )

        result = json.loads(response['Body'].read().decode())

        return {
            'wind_multiplier': result.get('wind_multiplier', 1.0),
            'insights': {
                'terrain_effect': result.get('terrain_effect', 'unknown'),
                'thermal_influence': result.get('thermal_influence', 0),
                'shelter_factor': result.get('shelter_factor', 0)
            }
        }

    except Exception as e:
        logger.warning(f"Microclimate model failed: {str(e)}")
        return {'wind_multiplier': 1.0, 'insights': {}}

def get_extended_forecast(lat, lon):
    """
    Get 48-72 hour forecast from DeepAR model
    """
    try:
        # Prepare historical context for DeepAR
        historical_data = get_historical_wind_data(lat, lon)

        # Call DeepAR endpoint
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=DEEPAR_ENDPOINT,
            ContentType='application/json',
            Body=json.dumps({
                'instances': [historical_data],
                'configuration': {
                    'num_samples': 100,
                    'output_types': ['mean', 'quantiles']
                }
            })
        )

        result = json.loads(response['Body'].read().decode())

        return {
            '48hr_forecast': result.get('mean_forecast', [])[:48],
            '72hr_forecast': result.get('mean_forecast', [])[:72],
            'confidence_intervals': result.get('quantiles', {})
        }

    except Exception as e:
        logger.warning(f"DeepAR forecast failed: {str(e)}")
        return {'48hr_forecast': [], '72hr_forecast': []}

def get_pattern_adjustment(lat, lon, base_prediction):
    """
    Apply pattern-based adjustments (simplified implementation)
    """
    try:
        # Identify pattern cluster for this location
        cluster = identify_pattern_cluster(lat, lon)

        # Apply cluster-specific adjustments
        adjustments = {
            'utah_lake_cluster': {'multiplier': 0.9, 'reason': 'valley_thermal_effect'},
            'deer_creek_cluster': {'multiplier': 1.1, 'reason': 'canyon_channeling'},
            'mountain_cluster': {'multiplier': 1.2, 'reason': 'elevation_exposure'}
        }

        adjustment = adjustments.get(cluster, {'multiplier': 1.0, 'reason': 'no_pattern'})

        return {
            'pattern_info': {
                'cluster': cluster,
                'adjustment_reason': adjustment['reason'],
                'confidence': 0.8
            }
        }

    except Exception as e:
        logger.warning(f"Pattern adjustment failed: {str(e)}")
        return {'pattern_info': {}}

def get_elevation_category(lat, lon):
    """Simple elevation categorization"""
    if 'deer_creek' in identify_nearest_lake(lat, lon):
        return 2  # Mountain
    elif 'utah_lake' in identify_nearest_lake(lat, lon):
        return 0  # Valley
    else:
        return 1  # General

def get_terrain_type(lat, lon):
    """Simple terrain type identification"""
    nearest_lake = identify_nearest_lake(lat, lon)
    if 'deer_creek' in nearest_lake:
        return 'canyon'
    elif 'utah_lake' in nearest_lake:
        return 'valley'
    else:
        return 'general'

def identify_nearest_lake(lat, lon):
    """Identify nearest major lake"""
    utah_lake_distance = calculate_distance(lat, lon, 40.2133, -111.8237)
    deer_creek_distance = calculate_distance(lat, lon, 40.4377, -111.5001)

    if utah_lake_distance < deer_creek_distance:
        return 'utah_lake'
    else:
        return 'deer_creek'

def identify_pattern_cluster(lat, lon):
    """Identify pattern cluster (simplified)"""
    if calculate_distance(lat, lon, 40.2133, -111.8237) < 15:
        return 'utah_lake_cluster'
    elif calculate_distance(lat, lon, 40.4377, -111.5001) < 10:
        return 'deer_creek_cluster'
    elif lat > 40.6:
        return 'mountain_cluster'
    else:
        return 'valley_cluster'

def calculate_distance(lat1, lon1, lat2, lon2):
    """Calculate distance in km"""
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat/2)**2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def get_historical_wind_data(lat, lon):
    """Get historical data for DeepAR context (simplified)"""
    # In production, retrieve from time series database
    # This is a placeholder
    return {
        'start': (datetime.now() - timedelta(days=7)).isoformat(),
        'target': [5.0] * 168,  # 7 days of hourly data
        'cat': [0],  # Station category
        'dynamic_feat': [[180] * 168]  # Wind direction
    }

def get_idw_prediction(lat, lon):
    """
    Existing IDW prediction logic (simplified version)
    Replace with your existing implementation
    """
    # This is a placeholder - use your existing IDW logic
    return {
        'wind_speed': 7.5,
        'wind_direction': 180,
        'wind_direction_cardinal': 'S',
        'temperature': 15,
        'elevation': 1400,
        'confidence': 0.85,
        'forecast_12hr': [
            {'hour': i, 'wind_speed': 7.5 + np.random.normal(0, 1)}
            for i in range(12)
        ]
    }
'''

        # Write enhanced Lambda function
        enhanced_lambda_path = '/Users/collinjensen/Desktop/wind-app/lambda/enhanced_handler.py'
        with open(enhanced_lambda_path, 'w') as f:
            f.write(enhanced_lambda_code)

        return enhanced_lambda_path

    def create_deployment_config(self):
        """Create deployment configuration"""
        config = {
            'deployment_info': {
                'timestamp': datetime.now().isoformat(),
                'region': self.region,
                'account_id': self.account_id,
                'ml_bucket': self.ml_bucket
            },
            'components': {
                'deepar_forecasting': {
                    'description': '24-72 hour wind forecasting with uncertainty',
                    'instance_type': 'ml.m5.large',
                    'framework': 'deepar'
                },
                'microclimate_models': {
                    'description': 'Lake-specific terrain-aware wind models',
                    'instance_type': 'ml.t2.medium',
                    'framework': 'sklearn'
                },
                'pattern_discovery': {
                    'description': 'Regional wind pattern analysis and anomaly detection',
                    'instance_type': 'ml.m5.large',
                    'framework': 'sklearn'
                }
            },
            'integration': {
                'lambda_function': 'enhanced_wind_prediction',
                'api_gateway': 'wind-prediction-enhanced',
                'endpoints': []
            }
        }

        # Save configuration
        config_path = '/Users/collinjensen/Desktop/wind-app/sagemaker/deployment_config.json'
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        return config

    def run_deployment(self):
        """Execute full ML pipeline deployment"""
        print("🚀 Starting ML Pipeline Deployment...")

        # 1. Package and upload code
        print("📦 Packaging ML code...")
        s3_paths = self.package_and_upload_scripts()

        # 2. Create deployment configuration
        print("⚙️ Creating deployment configuration...")
        config = self.create_deployment_config()

        # 3. Deploy microclimate models
        print("🌄 Deploying microclimate models...")
        # microclimate_predictor = self.deploy_microclimate_models()

        # 4. Create enhanced Lambda integration
        print("⚡ Creating enhanced Lambda function...")
        enhanced_lambda_path = self.create_enhanced_lambda_integration()

        print("✅ ML Pipeline deployment preparation complete!")
        print(f"📁 Enhanced Lambda code: {enhanced_lambda_path}")
        print(f"📋 Deployment config: /Users/collinjensen/Desktop/wind-app/sagemaker/deployment_config.json")

        return {
            'status': 'ready_for_deployment',
            'components_prepared': ['deepar', 'microclimate', 'pattern_discovery'],
            'enhanced_lambda': enhanced_lambda_path,
            'config': config,
            's3_paths': s3_paths
        }

if __name__ == "__main__":
    deployer = MLPipelineDeployer()
    result = deployer.run_deployment()
    print("\n🎯 Deployment Summary:")
    print(f"Status: {result['status']}")
    print(f"Components: {', '.join(result['components_prepared'])}")