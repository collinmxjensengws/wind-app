"""
Lake-Specific Microclimate Modeling
Terrain-aware wind models that account for local geographic features
"""

import boto3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import sagemaker
from sagemaker.sklearn import SKLearn
from sagemaker.pytorch import PyTorch
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import elevation
import rasterio
from pyproj import Transformer

class LakeSpecificMicroclimateModoler:
    def __init__(self):
        self.sagemaker_session = sagemaker.Session()
        self.role = sagemaker.get_execution_role()
        self.bucket = f'wind-microclimate-{self.sagemaker_session.account_id()}'
        self.region = boto3.Session().region_name

        # Lake-specific configurations
        self.lake_configs = {
            'utah_lake': {
                'center_lat': 40.2133, 'center_lon': -111.8237,
                'size_km2': 380, 'max_depth_m': 4.3, 'elevation_m': 1368,
                'terrain_type': 'flat_valley', 'mountain_proximity': 'close_east_west'
            },
            'deer_creek': {
                'center_lat': 40.4377, 'center_lon': -111.5001,
                'size_km2': 1.2, 'max_depth_m': 40, 'elevation_m': 1680,
                'terrain_type': 'mountain_canyon', 'mountain_proximity': 'surrounded'
            }
        }

        self.s3_client = boto3.client('s3')
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        """Ensure S3 bucket exists for model artifacts"""
        try:
            self.s3_client.create_bucket(Bucket=self.bucket)
        except:
            pass  # Bucket might already exist

    def extract_terrain_features(self, lat, lon, radius_km=5):
        """
        Extract terrain-based features around a given coordinate
        """
        # Convert to UTM for distance calculations
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:32612")  # Utah UTM zone
        x, y = transformer.transform(lat, lon)

        # Grid around the point
        grid_size = 0.01  # degrees (~1km)
        lat_range = np.arange(lat - radius_km*0.01, lat + radius_km*0.01, grid_size)
        lon_range = np.arange(lon - radius_km*0.01, lon + radius_km*0.01, grid_size)

        elevations = []
        distances = []

        for grid_lat in lat_range:
            for grid_lon in lon_range:
                # Calculate distance from center point
                grid_x, grid_y = transformer.transform(grid_lat, grid_lon)
                distance = np.sqrt((x - grid_x)**2 + (y - grid_y)**2) / 1000  # km

                if distance <= radius_km:
                    # Get elevation (simplified - in production use DEM data)
                    elev = self._get_elevation(grid_lat, grid_lon)
                    elevations.append(elev)
                    distances.append(distance)

        elevations = np.array(elevations)

        return {
            'mean_elevation': np.mean(elevations),
            'elevation_std': np.std(elevations),
            'elevation_range': np.max(elevations) - np.min(elevations),
            'terrain_roughness': np.std(elevations) / np.mean(elevations) if np.mean(elevations) > 0 else 0,
            'max_elevation_nearby': np.max(elevations),
            'min_elevation_nearby': np.min(elevations),
            'elevation_gradient_north': self._calculate_gradient(elevations, 'north'),
            'elevation_gradient_east': self._calculate_gradient(elevations, 'east'),
            'valley_shelter_index': self._calculate_shelter_index(elevations, lat, lon),
            'water_body_influence': self._calculate_water_influence(lat, lon)
        }

    def _get_elevation(self, lat, lon):
        """Get elevation at a point (simplified version)"""
        # In production, use USGS DEM data or elevation APIs
        # This is a simplified approximation for Utah region
        base_elevation = 1400  # Base Utah valley elevation

        # Simple terrain model - higher elevations east and west of valley
        distance_from_valley_center = abs(lon + 111.8) * 111  # Rough km conversion
        mountain_effect = max(0, distance_from_valley_center - 10) * 50

        # Add some realistic variation
        variation = np.random.normal(0, 50)

        return base_elevation + mountain_effect + variation

    def _calculate_gradient(self, elevations, direction):
        """Calculate elevation gradient in a direction"""
        # Simplified gradient calculation
        if direction == 'north':
            return np.mean(np.diff(elevations[:len(elevations)//2]))
        else:  # east
            return np.mean(np.diff(elevations[::2]))

    def _calculate_shelter_index(self, elevations, lat, lon):
        """Calculate how sheltered a location is from wind"""
        # Higher values = more sheltered
        elevation_at_point = self._get_elevation(lat, lon)
        surrounding_max = np.max(elevations)

        if surrounding_max > elevation_at_point:
            shelter_ratio = (surrounding_max - elevation_at_point) / surrounding_max
            return min(shelter_ratio, 1.0)
        return 0.0

    def _calculate_water_influence(self, lat, lon):
        """Calculate influence of nearby water bodies on wind patterns"""
        # Distance to major water bodies affects local wind patterns
        utah_lake_distance = self._calculate_distance(lat, lon, 40.2133, -111.8237)
        deer_creek_distance = self._calculate_distance(lat, lon, 40.4377, -111.5001)
        gsl_distance = self._calculate_distance(lat, lon, 40.7606, -112.2049)  # Great Salt Lake

        # Water influence decreases with distance
        utah_lake_influence = max(0, 1 - utah_lake_distance / 50)  # 50km max influence
        deer_creek_influence = max(0, 1 - deer_creek_distance / 20)  # 20km max influence
        gsl_influence = max(0, 1 - gsl_distance / 100)  # 100km max influence

        return utah_lake_influence + deer_creek_influence + gsl_influence

    def _calculate_distance(self, lat1, lon1, lat2, lon2):
        """Calculate distance between two points in km"""
        # Haversine formula
        R = 6371  # Earth's radius in km

        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)

        a = (np.sin(dlat/2)**2 +
             np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)

        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        return R * c

    def create_microclimate_features(self, lat, lon, datetime_obj):
        """
        Create comprehensive feature set for microclimate modeling
        """
        # Terrain features
        terrain_features = self.extract_terrain_features(lat, lon)

        # Temporal features
        hour = datetime_obj.hour
        day_of_year = datetime_obj.timetuple().tm_yday
        month = datetime_obj.month

        # Solar angle and thermal effects
        solar_elevation = self._calculate_solar_elevation(lat, lon, datetime_obj)
        thermal_effect = self._calculate_thermal_effect(hour, solar_elevation)

        # Lake-specific features
        lake_type = self._identify_lake_type(lat, lon)
        lake_features = self.lake_configs.get(lake_type, {})

        features = {
            # Location
            'latitude': lat,
            'longitude': lon,

            # Terrain
            **terrain_features,

            # Temporal
            'hour_of_day': hour,
            'day_of_year': day_of_year,
            'month': month,
            'hour_sin': np.sin(2 * np.pi * hour / 24),
            'hour_cos': np.cos(2 * np.pi * hour / 24),
            'day_sin': np.sin(2 * np.pi * day_of_year / 365),
            'day_cos': np.cos(2 * np.pi * day_of_year / 365),

            # Solar/thermal
            'solar_elevation': solar_elevation,
            'thermal_effect': thermal_effect,

            # Lake-specific
            'lake_size_km2': lake_features.get('size_km2', 0),
            'lake_depth_m': lake_features.get('max_depth_m', 0),
            'lake_elevation_m': lake_features.get('elevation_m', 0),
            'terrain_type_mountain': 1 if lake_features.get('terrain_type') == 'mountain_canyon' else 0,
            'mountain_proximity_surrounded': 1 if lake_features.get('mountain_proximity') == 'surrounded' else 0,

            # Interaction terms
            'hour_elevation_interaction': hour * terrain_features['mean_elevation'] / 1000,
            'thermal_shelter_interaction': thermal_effect * terrain_features['valley_shelter_index'],
            'water_distance_interaction': terrain_features['water_body_influence'] * thermal_effect
        }

        return features

    def _calculate_solar_elevation(self, lat, lon, datetime_obj):
        """Calculate solar elevation angle (simplified)"""
        # Simplified solar position calculation
        day_of_year = datetime_obj.timetuple().tm_yday
        hour = datetime_obj.hour + datetime_obj.minute / 60.0

        # Declination angle
        declination = 23.45 * np.sin(np.radians(360 * (284 + day_of_year) / 365))

        # Hour angle
        hour_angle = 15 * (hour - 12)

        # Solar elevation
        elevation = np.arcsin(
            np.sin(np.radians(declination)) * np.sin(np.radians(lat)) +
            np.cos(np.radians(declination)) * np.cos(np.radians(lat)) * np.cos(np.radians(hour_angle))
        )

        return np.degrees(elevation)

    def _calculate_thermal_effect(self, hour, solar_elevation):
        """Calculate thermal wind effects based on solar heating"""
        # Thermal effects are strongest in afternoon
        if 10 <= hour <= 18 and solar_elevation > 0:
            thermal_strength = solar_elevation / 90.0  # Normalize to 0-1
            afternoon_boost = np.sin(np.pi * (hour - 10) / 8)  # Peak at 2 PM
            return thermal_strength * afternoon_boost
        return 0.0

    def _identify_lake_type(self, lat, lon):
        """Identify which lake this coordinate is closest to"""
        utah_lake_distance = self._calculate_distance(lat, lon, 40.2133, -111.8237)
        deer_creek_distance = self._calculate_distance(lat, lon, 40.4377, -111.5001)

        if utah_lake_distance < deer_creek_distance and utah_lake_distance < 10:
            return 'utah_lake'
        elif deer_creek_distance < 10:
            return 'deer_creek'
        else:
            return 'general'

    def train_lake_specific_model(self, training_data, lake_name):
        """
        Train a lake-specific model using enhanced features
        """
        # Convert training data to feature matrix
        X = []
        y = []

        for record in training_data:
            features = self.create_microclimate_features(
                record['lat'], record['lon'], record['datetime']
            )
            X.append(list(features.values()))
            y.append(record['wind_speed'])

        X = np.array(X)
        y = np.array(y)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train ensemble model
        model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            subsample=0.8
        )

        model.fit(X_train_scaled, y_train)

        # Evaluate
        train_score = model.score(X_train_scaled, y_train)
        test_score = model.score(X_test_scaled, y_test)

        print(f"{lake_name} Model Performance:")
        print(f"Training R²: {train_score:.3f}")
        print(f"Testing R²: {test_score:.3f}")

        return {
            'model': model,
            'scaler': scaler,
            'feature_names': list(self.create_microclimate_features(40.0, -111.0, datetime.now()).keys()),
            'performance': {'train_r2': train_score, 'test_r2': test_score}
        }

    def save_model_to_s3(self, model_artifacts, lake_name):
        """Save trained model to S3"""
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as temp_dir:
            # Save model components
            model_path = os.path.join(temp_dir, f'{lake_name}_model.joblib')
            scaler_path = os.path.join(temp_dir, f'{lake_name}_scaler.joblib')
            metadata_path = os.path.join(temp_dir, f'{lake_name}_metadata.json')

            joblib.dump(model_artifacts['model'], model_path)
            joblib.dump(model_artifacts['scaler'], scaler_path)

            with open(metadata_path, 'w') as f:
                json.dump({
                    'feature_names': model_artifacts['feature_names'],
                    'performance': model_artifacts['performance'],
                    'created_at': datetime.now().isoformat()
                }, f, indent=2)

            # Upload to S3
            for file_path in [model_path, scaler_path, metadata_path]:
                key = f'microclimate-models/{lake_name}/{os.path.basename(file_path)}'
                self.s3_client.upload_file(file_path, self.bucket, key)

        return f's3://{self.bucket}/microclimate-models/{lake_name}/'

def generate_sample_microclimate_data():
    """Generate sample training data for microclimate models"""
    np.random.seed(42)

    data = []

    # Utah Lake sample points
    utah_lake_points = [
        (40.1189, -111.8854), (40.2133, -111.8237), (40.3006, -111.8237)
    ]

    # Deer Creek sample points
    deer_creek_points = [
        (40.4109, -111.5214), (40.4377, -111.5001), (40.4681, -111.4814)
    ]

    all_points = utah_lake_points + deer_creek_points

    # Generate data for past 30 days, every 3 hours
    start_date = datetime.now() - timedelta(days=30)

    for point in all_points:
        lat, lon = point
        current_date = start_date

        while current_date < datetime.now():
            # Simulate wind speed with realistic patterns
            base_wind = 5.0
            hour_effect = 2 * np.sin(np.pi * current_date.hour / 12)  # Diurnal cycle
            seasonal_effect = 1 * np.sin(2 * np.pi * current_date.timetuple().tm_yday / 365)
            elevation_effect = (lat - 40.0) * 10  # Higher latitudes = more wind
            random_noise = np.random.normal(0, 1.5)

            wind_speed = max(0, base_wind + hour_effect + seasonal_effect + elevation_effect + random_noise)

            data.append({
                'lat': lat,
                'lon': lon,
                'datetime': current_date,
                'wind_speed': wind_speed
            })

            current_date += timedelta(hours=3)

    return data

if __name__ == "__main__":
    # Example usage
    modeler = LakeSpecificMicroclimateModoler()

    # Generate sample data
    training_data = generate_sample_microclimate_data()
    print(f"Generated {len(training_data)} training samples")

    # Train models for each lake
    utah_lake_data = [d for d in training_data if modeler._identify_lake_type(d['lat'], d['lon']) == 'utah_lake']
    deer_creek_data = [d for d in training_data if modeler._identify_lake_type(d['lat'], d['lon']) == 'deer_creek']

    print(f"Utah Lake samples: {len(utah_lake_data)}")
    print(f"Deer Creek samples: {len(deer_creek_data)}")

    # Train Utah Lake model
    if utah_lake_data:
        utah_model = modeler.train_lake_specific_model(utah_lake_data, 'utah_lake')
        # utah_s3_path = modeler.save_model_to_s3(utah_model, 'utah_lake')

    # Train Deer Creek model
    if deer_creek_data:
        deer_creek_model = modeler.train_lake_specific_model(deer_creek_data, 'deer_creek')
        # deer_s3_path = modeler.save_model_to_s3(deer_creek_model, 'deer_creek')

    # Example feature extraction
    sample_features = modeler.create_microclimate_features(40.4377, -111.5001, datetime.now())
    print("\nSample features for Deer Creek:")
    for key, value in sample_features.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")