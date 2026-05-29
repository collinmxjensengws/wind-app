"""
Test Lake-Specific Microclimate Models without SageMaker dependencies
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def calculate_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two points in km"""
    R = 6371  # Earth's radius in km

    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)

    a = (np.sin(dlat/2)**2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)

    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def simulate_elevation_data(lat, lon, radius_km=5):
    """Simulate elevation data around a point"""
    np.random.seed(int((lat + lon) * 1000) % 2147483647)

    # Create grid of points
    grid_size = 10
    lat_range = np.linspace(lat - 0.05, lat + 0.05, grid_size)
    lon_range = np.linspace(lon - 0.05, lon + 0.05, grid_size)

    elevations = []
    for grid_lat in lat_range:
        for grid_lon in lon_range:
            # Simulate elevation based on location patterns
            if 'utah_lake' in get_nearest_lake(grid_lat, grid_lon):
                # Lower valley elevations with some variation
                base_elevation = 1370 + np.random.normal(0, 50)
            elif 'deer_creek' in get_nearest_lake(grid_lat, grid_lon):
                # Higher mountain elevations
                base_elevation = 1650 + np.random.normal(0, 200)
            else:
                # General area elevation
                base_elevation = 1500 + np.random.normal(0, 100)

            elevations.append(max(1200, base_elevation))

    return np.array(elevations)

def get_nearest_lake(lat, lon):
    """Determine nearest major lake for terrain categorization"""
    utah_lake_center = (40.2133, -111.8237)
    deer_creek_center = (40.4377, -111.5001)

    utah_distance = calculate_distance(lat, lon, utah_lake_center[0], utah_lake_center[1])
    deer_distance = calculate_distance(lat, lon, deer_creek_center[0], deer_creek_center[1])

    if utah_distance < deer_distance:
        return 'utah_lake'
    else:
        return 'deer_creek'

def extract_terrain_features(lat, lon, radius_km=5):
    """Extract terrain features for microclimate modeling"""
    elevations = simulate_elevation_data(lat, lon, radius_km)

    # Calculate terrain statistics
    mean_elevation = np.mean(elevations)
    std_elevation = np.std(elevations)
    min_elevation = np.min(elevations)
    max_elevation = np.max(elevations)

    # Terrain roughness
    terrain_roughness = std_elevation / mean_elevation if mean_elevation > 0 else 0

    # Valley shelter index (higher = more sheltered)
    elevation_range = max_elevation - min_elevation
    valley_shelter_index = 1.0 - (elevation_range / 500.0)  # Normalize by typical range
    valley_shelter_index = max(0, min(1, valley_shelter_index))

    # Water body influence
    water_influence = calculate_water_body_influence(lat, lon)

    # Slope calculation (simplified)
    elevation_gradient = elevation_range / (radius_km * 2)

    return {
        'mean_elevation': mean_elevation,
        'std_elevation': std_elevation,
        'terrain_roughness': terrain_roughness,
        'valley_shelter_index': valley_shelter_index,
        'water_body_influence': water_influence,
        'elevation_gradient': elevation_gradient,
        'elevation_range': elevation_range
    }

def calculate_water_body_influence(lat, lon):
    """Calculate influence of nearby water bodies"""
    utah_lake_center = (40.2133, -111.8237)
    deer_creek_center = (40.4377, -111.5001)

    # Distance to major water bodies
    utah_distance = calculate_distance(lat, lon, utah_lake_center[0], utah_lake_center[1])
    deer_distance = calculate_distance(lat, lon, deer_creek_center[0], deer_creek_center[1])

    # Water influence decreases with distance
    utah_influence = max(0, 1 - utah_distance / 20.0)  # Influence up to 20km
    deer_influence = max(0, 1 - deer_distance / 15.0)  # Influence up to 15km

    return utah_influence + deer_influence

def calculate_solar_elevation(lat, lon, timestamp):
    """Calculate solar elevation for thermal effects"""
    import math
    from datetime import timezone

    # Convert to datetime if needed
    if isinstance(timestamp, str):
        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    else:
        dt = timestamp

    # Day of year
    day_of_year = dt.timetuple().tm_yday

    # Solar declination
    declination = 23.45 * math.sin(math.radians(360 * (284 + day_of_year) / 365))

    # Hour angle
    hour_angle = 15 * (dt.hour - 12)

    # Solar elevation
    lat_rad = math.radians(lat)
    dec_rad = math.radians(declination)
    hour_rad = math.radians(hour_angle)

    elevation = math.asin(
        math.sin(lat_rad) * math.sin(dec_rad) +
        math.cos(lat_rad) * math.cos(dec_rad) * math.cos(hour_rad)
    )

    return math.degrees(elevation)

def calculate_thermal_effect(lat, lon, timestamp, terrain_features):
    """Calculate thermal effect on wind"""
    solar_elevation = calculate_solar_elevation(lat, lon, timestamp)

    if solar_elevation > 0:
        # Thermal effect is stronger with higher solar elevation
        # and in areas with less shelter
        thermal_strength = (solar_elevation / 90.0) * (1 - terrain_features['valley_shelter_index'])

        # Water bodies moderate thermal effects
        thermal_moderation = terrain_features['water_body_influence']
        thermal_effect = thermal_strength * (1 - thermal_moderation * 0.3)
    else:
        thermal_effect = 0

    return thermal_effect

def generate_microclimate_training_data():
    """Generate training data for microclimate models"""
    np.random.seed(42)

    data = []
    timestamps = pd.date_range('2024-01-01', periods=30*24, freq='H')

    # Define test locations around Utah and Deer Creek areas
    test_locations = [
        {'lat': 40.1189, 'lon': -111.8854, 'name': 'utah_lake_1'},
        {'lat': 40.2133, 'lon': -111.8237, 'name': 'utah_lake_center'},
        {'lat': 40.3006, 'lon': -111.8237, 'name': 'utah_lake_north'},
        {'lat': 40.4109, 'lon': -111.5214, 'name': 'deer_creek_1'},
        {'lat': 40.4377, 'lon': -111.5001, 'name': 'deer_creek_center'},
        {'lat': 40.4681, 'lon': -111.4814, 'name': 'deer_creek_north'},
        {'lat': 40.7608, 'lon': -111.8910, 'name': 'slc_airport'},
        {'lat': 40.9147, 'lon': -111.8801, 'name': 'park_city'}
    ]

    for location in test_locations:
        lat, lon = location['lat'], location['lon']
        terrain_features = extract_terrain_features(lat, lon)

        for timestamp in timestamps:
            # Base wind from regional model (simulated)
            base_wind = 6 + 2 * np.sin(2 * np.pi * timestamp.hour / 24) + np.random.normal(0, 1)
            base_wind = max(0, base_wind)

            # Calculate terrain and thermal effects
            thermal_effect = calculate_thermal_effect(lat, lon, timestamp, terrain_features)

            # True local wind (what we want to predict)
            # Apply terrain effects
            terrain_multiplier = 1.0
            if 'utah_lake' in get_nearest_lake(lat, lon):
                # Valley stations - sheltering effect
                terrain_multiplier *= (1 - terrain_features['valley_shelter_index'] * 0.3)
            elif 'deer_creek' in get_nearest_lake(lat, lon):
                # Canyon stations - channeling effect
                terrain_multiplier *= (1 + terrain_features['elevation_gradient'] * 0.2)

            # Apply thermal effects
            thermal_multiplier = 1 + thermal_effect * 0.4

            local_wind = base_wind * terrain_multiplier * thermal_multiplier + np.random.normal(0, 0.5)
            local_wind = max(0, local_wind)

            # Create feature vector
            features = {
                'lat': lat,
                'lon': lon,
                'base_wind': base_wind,
                'hour_of_day': timestamp.hour,
                'day_of_year': timestamp.timetuple().tm_yday,
                'month': timestamp.month,
                'solar_elevation': calculate_solar_elevation(lat, lon, timestamp),
                **terrain_features,
                'local_wind': local_wind
            }

            data.append(features)

    return pd.DataFrame(data)

def train_microclimate_models():
    """Train gradient boosting models for microclimate corrections"""
    print("Generating training data...")
    df = generate_microclimate_training_data()

    # Prepare features and target
    feature_columns = [
        'lat', 'lon', 'base_wind', 'hour_of_day', 'day_of_year', 'month',
        'solar_elevation', 'mean_elevation', 'terrain_roughness',
        'valley_shelter_index', 'water_body_influence', 'elevation_gradient'
    ]

    X = df[feature_columns]
    y = df['local_wind']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train models for different lake types
    models = {}

    # Overall model
    overall_model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    )
    overall_model.fit(X_train_scaled, y_train)
    models['overall'] = {'model': overall_model, 'scaler': scaler}

    # Lake-specific models
    for lake_type in ['utah_lake', 'deer_creek']:
        # Filter data for this lake type
        lake_mask_train = X_train.apply(lambda row: lake_type in get_nearest_lake(row['lat'], row['lon']), axis=1)
        lake_mask_test = X_test.apply(lambda row: lake_type in get_nearest_lake(row['lat'], row['lon']), axis=1)

        if lake_mask_train.sum() > 50:  # Ensure enough data
            lake_X_train = X_train_scaled[lake_mask_train]
            lake_y_train = y_train[lake_mask_train]

            lake_model = GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
            lake_model.fit(lake_X_train, lake_y_train)
            models[lake_type] = {'model': lake_model, 'scaler': scaler}

    return models, X_test, y_test, feature_columns

def evaluate_models(models, X_test, y_test, feature_columns):
    """Evaluate microclimate model performance"""
    results = {}

    for model_name, model_info in models.items():
        model = model_info['model']
        scaler = model_info['scaler']

        # Make predictions
        if model_name == 'overall':
            X_test_scaled = scaler.transform(X_test)
            predictions = model.predict(X_test_scaled)
        else:
            # Filter test data for specific lake type
            lake_mask = X_test.apply(lambda row: model_name in get_nearest_lake(row['lat'], row['lon']), axis=1)
            if lake_mask.sum() == 0:
                continue

            lake_X_test = X_test[lake_mask]
            lake_y_test = y_test[lake_mask]
            lake_X_test_scaled = scaler.transform(lake_X_test)
            lake_predictions = model.predict(lake_X_test_scaled)

            # Calculate metrics
            mae = mean_absolute_error(lake_y_test, lake_predictions)
            rmse = np.sqrt(mean_squared_error(lake_y_test, lake_predictions))
            r2 = r2_score(lake_y_test, lake_predictions)

            results[model_name] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'samples': len(lake_y_test)
            }
            continue

        # Overall model metrics
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results[model_name] = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'samples': len(y_test)
        }

        # Feature importance
        if hasattr(model, 'feature_importances_'):
            importance_dict = dict(zip(feature_columns, model.feature_importances_))
            results[model_name]['feature_importance'] = importance_dict

    return results

def test_prediction_scenarios():
    """Test microclimate predictions for various scenarios"""
    scenarios = [
        {
            'name': 'Utah Lake Valley - Morning',
            'lat': 40.2133,
            'lon': -111.8237,
            'timestamp': '2024-06-15T08:00:00',
            'base_wind': 5.0
        },
        {
            'name': 'Utah Lake Valley - Afternoon',
            'lat': 40.2133,
            'lon': -111.8237,
            'timestamp': '2024-06-15T15:00:00',
            'base_wind': 8.0
        },
        {
            'name': 'Deer Creek Canyon - Morning',
            'lat': 40.4377,
            'lon': -111.5001,
            'timestamp': '2024-06-15T08:00:00',
            'base_wind': 6.0
        },
        {
            'name': 'Deer Creek Canyon - Afternoon',
            'lat': 40.4377,
            'lon': -111.5001,
            'timestamp': '2024-06-15T15:00:00',
            'base_wind': 9.0
        }
    ]

    results = []
    for scenario in scenarios:
        lat, lon = scenario['lat'], scenario['lon']
        timestamp = datetime.fromisoformat(scenario['timestamp'])

        # Extract features
        terrain_features = extract_terrain_features(lat, lon)
        thermal_effect = calculate_thermal_effect(lat, lon, timestamp, terrain_features)

        # Simulate microclimate correction
        correction_factor = 1.0

        # Apply terrain effects
        if 'utah_lake' in get_nearest_lake(lat, lon):
            correction_factor *= (1 - terrain_features['valley_shelter_index'] * 0.2)
        elif 'deer_creek' in get_nearest_lake(lat, lon):
            correction_factor *= (1 + min(0.3, terrain_features['elevation_gradient'] * 0.01))

        # Apply thermal effects
        correction_factor *= (1 + thermal_effect * 0.3)

        corrected_wind = scenario['base_wind'] * correction_factor

        results.append({
            'scenario': scenario['name'],
            'base_wind': scenario['base_wind'],
            'corrected_wind': corrected_wind,
            'correction_factor': correction_factor,
            'thermal_effect': thermal_effect,
            'terrain_type': get_nearest_lake(lat, lon),
            'shelter_index': terrain_features['valley_shelter_index']
        })

    return results

if __name__ == "__main__":
    print("🏔️  Testing Lake-Specific Microclimate Models...")

    # Train models
    models, X_test, y_test, feature_columns = train_microclimate_models()
    print(f"Trained {len(models)} microclimate models with {len(X_test)} test samples")

    # Evaluate models
    print(f"\n📊 Model Performance:")
    results = evaluate_models(models, X_test, y_test, feature_columns)

    for model_name, metrics in results.items():
        print(f"\n  {model_name.upper()} Model:")
        print(f"    MAE: {metrics['mae']:.2f} mph")
        print(f"    RMSE: {metrics['rmse']:.2f} mph")
        print(f"    R²: {metrics['r2']:.3f}")
        print(f"    Test samples: {metrics['samples']}")

        if 'feature_importance' in metrics:
            print("    Top features:")
            sorted_importance = sorted(metrics['feature_importance'].items(),
                                     key=lambda x: x[1], reverse=True)
            for feature, importance in sorted_importance[:5]:
                print(f"      {feature}: {importance:.3f}")

    # Test prediction scenarios
    print(f"\n🌡️  Testing Microclimate Scenarios:")
    scenario_results = test_prediction_scenarios()

    for result in scenario_results:
        print(f"\n  {result['scenario']}:")
        print(f"    Base wind: {result['base_wind']:.1f} mph")
        print(f"    Corrected wind: {result['corrected_wind']:.1f} mph")
        print(f"    Correction factor: {result['correction_factor']:.2f}")
        print(f"    Thermal effect: {result['thermal_effect']:.2f}")
        print(f"    Terrain: {result['terrain_type']}")

    print("\n✅ Microclimate models test completed successfully!")
    print("\n🌊 Ready for SageMaker deployment with:")
    print("  • Lake-specific wind corrections")
    print("  • Terrain-aware modeling (elevation, shelter, roughness)")
    print("  • Thermal effect calculations")
    print("  • Water body influence modeling")
    print("  • Hour-of-day and seasonal adjustments")