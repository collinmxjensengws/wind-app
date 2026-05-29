"""
Regional Wind Pattern Discovery using Unsupervised Learning
Discovers hidden patterns and relationships in regional wind data
"""

import boto3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import sagemaker
from sagemaker.sklearn import SKLearn
import joblib
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA, NMF
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

class RegionalWindPatternDiscovery:
    def __init__(self):
        self.sagemaker_session = sagemaker.Session()
        self.role = sagemaker.get_execution_role()
        self.bucket = f'wind-patterns-{self.sagemaker_session.account_id()}'
        self.region = boto3.Session().region_name
        self.s3_client = boto3.client('s3')

        # Station coordinates for spatial analysis
        self.stations = {
            # Utah Lake region
            'utah_lake_1': {'lat': 40.1189, 'lon': -111.8854},
            'utah_lake_2': {'lat': 40.2133, 'lon': -111.8237},
            'utah_lake_3': {'lat': 40.3006, 'lon': -111.8237},

            # Deer Creek region
            'deer_creek_1': {'lat': 40.4109, 'lon': -111.5214},
            'deer_creek_2': {'lat': 40.4377, 'lon': -111.5001},
            'deer_creek_3': {'lat': 40.4681, 'lon': -111.4814},

            # Salt Lake Valley
            'slc_airport': {'lat': 40.7608, 'lon': -111.8910},
            'slc_west': {'lat': 40.6989, 'lon': -111.9577},
            'sandy': {'lat': 40.5233, 'lon': -111.8878},

            # Mountain regions
            'park_city': {'lat': 40.9147, 'lon': -111.8801},
            'alta': {'lat': 40.6481, 'lon': -111.4979},
            'provo': {'lat': 40.2338, 'lon': -111.6585}
        }

        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        """Ensure S3 bucket exists"""
        try:
            self.s3_client.create_bucket(Bucket=self.bucket)
        except:
            pass

    def create_spatial_features(self, station_data):
        """
        Create spatial features that capture relationships between stations
        """
        stations = list(station_data.keys())
        n_stations = len(stations)

        # Distance matrix
        distance_matrix = np.zeros((n_stations, n_stations))
        for i, station1 in enumerate(stations):
            for j, station2 in enumerate(stations):
                if i != j:
                    distance_matrix[i, j] = self._calculate_distance(
                        self.stations[station1]['lat'], self.stations[station1]['lon'],
                        self.stations[station2]['lat'], self.stations[station2]['lon']
                    )

        # Spatial correlation features
        spatial_features = {}

        for i, station in enumerate(stations):
            # Find nearby stations (within 50km)
            nearby_indices = np.where((distance_matrix[i] > 0) & (distance_matrix[i] < 50))[0]
            nearby_stations = [stations[idx] for idx in nearby_indices]

            if len(nearby_stations) > 0:
                # Calculate average distance to nearby stations
                avg_distance = np.mean(distance_matrix[i][nearby_indices])

                # Calculate average wind speed correlation with nearby stations
                correlations = []
                for nearby_station in nearby_stations:
                    if len(station_data[station]['wind_speeds']) == len(station_data[nearby_station]['wind_speeds']):
                        corr, _ = pearsonr(station_data[station]['wind_speeds'],
                                         station_data[nearby_station]['wind_speeds'])
                        if not np.isnan(corr):
                            correlations.append(corr)

                spatial_features[station] = {
                    'nearby_station_count': len(nearby_stations),
                    'avg_distance_to_nearby': avg_distance,
                    'avg_correlation_nearby': np.mean(correlations) if correlations else 0,
                    'isolation_index': 1 / len(nearby_stations) if nearby_stations else 1,
                    'position_lat': self.stations[station]['lat'],
                    'position_lon': self.stations[station]['lon'],
                    'elevation_category': self._get_elevation_category(station)
                }
            else:
                spatial_features[station] = {
                    'nearby_station_count': 0,
                    'avg_distance_to_nearby': 100,  # High isolation
                    'avg_correlation_nearby': 0,
                    'isolation_index': 1,
                    'position_lat': self.stations[station]['lat'],
                    'position_lon': self.stations[station]['lon'],
                    'elevation_category': self._get_elevation_category(station)
                }

        return spatial_features, distance_matrix

    def _get_elevation_category(self, station):
        """Categorize stations by elevation/terrain"""
        lat = self.stations[station]['lat']
        lon = self.stations[station]['lon']

        # Simple terrain classification for Utah region
        if 'park_city' in station or 'alta' in station:
            return 3  # High mountain
        elif 'deer_creek' in station:
            return 2  # Mid elevation canyon
        elif 'utah_lake' in station:
            return 0  # Valley floor
        else:
            return 1  # General valley

    def extract_temporal_patterns(self, station_data):
        """
        Extract temporal patterns from wind data
        """
        patterns = {}

        for station, data in station_data.items():
            wind_speeds = np.array(data['wind_speeds'])

            # Basic statistics
            patterns[station] = {
                'mean_wind': np.mean(wind_speeds),
                'std_wind': np.std(wind_speeds),
                'max_wind': np.max(wind_speeds),
                'min_wind': np.min(wind_speeds),

                # Percentiles
                'p25_wind': np.percentile(wind_speeds, 25),
                'p75_wind': np.percentile(wind_speeds, 75),
                'p95_wind': np.percentile(wind_speeds, 95),

                # Temporal patterns
                'diurnal_amplitude': self._calculate_diurnal_amplitude(wind_speeds),
                'weekly_variability': self._calculate_weekly_variability(wind_speeds),
                'calm_percentage': np.mean(wind_speeds < 2),  # Percentage of calm periods
                'strong_wind_percentage': np.mean(wind_speeds > 15),  # Strong wind periods

                # Persistence measures
                'wind_persistence': self._calculate_persistence(wind_speeds),
                'variability_index': np.std(wind_speeds) / np.mean(wind_speeds) if np.mean(wind_speeds) > 0 else 0,

                # Extreme event characteristics
                'gust_frequency': self._calculate_gust_frequency(wind_speeds),
                'calm_duration_avg': self._calculate_avg_calm_duration(wind_speeds)
            }

        return patterns

    def _calculate_diurnal_amplitude(self, wind_speeds):
        """Calculate the amplitude of diurnal wind variation"""
        # Assume hourly data
        hours_per_day = 24
        if len(wind_speeds) < hours_per_day:
            return 0

        # Reshape to days x hours
        n_complete_days = len(wind_speeds) // hours_per_day
        daily_data = wind_speeds[:n_complete_days * hours_per_day].reshape(n_complete_days, hours_per_day)

        # Average by hour of day
        hourly_means = np.mean(daily_data, axis=0)

        return np.max(hourly_means) - np.min(hourly_means)

    def _calculate_weekly_variability(self, wind_speeds):
        """Calculate weekly wind variability"""
        hours_per_week = 24 * 7
        if len(wind_speeds) < hours_per_week:
            return np.std(wind_speeds)

        n_complete_weeks = len(wind_speeds) // hours_per_week
        weekly_means = []

        for i in range(n_complete_weeks):
            week_data = wind_speeds[i*hours_per_week:(i+1)*hours_per_week]
            weekly_means.append(np.mean(week_data))

        return np.std(weekly_means)

    def _calculate_persistence(self, wind_speeds):
        """Calculate wind persistence (autocorrelation at lag 1)"""
        if len(wind_speeds) < 2:
            return 0

        return np.corrcoef(wind_speeds[:-1], wind_speeds[1:])[0, 1]

    def _calculate_gust_frequency(self, wind_speeds):
        """Calculate frequency of wind gusts (sudden increases)"""
        if len(wind_speeds) < 2:
            return 0

        wind_diffs = np.diff(wind_speeds)
        gust_threshold = np.std(wind_diffs) * 2  # Define gusts as 2 std above mean change

        return np.mean(wind_diffs > gust_threshold)

    def _calculate_avg_calm_duration(self, wind_speeds):
        """Calculate average duration of calm periods"""
        calm_threshold = 2.0  # mph
        is_calm = wind_speeds < calm_threshold

        calm_durations = []
        current_duration = 0

        for calm in is_calm:
            if calm:
                current_duration += 1
            else:
                if current_duration > 0:
                    calm_durations.append(current_duration)
                current_duration = 0

        return np.mean(calm_durations) if calm_durations else 0

    def discover_station_clusters(self, station_data):
        """
        Discover clusters of stations with similar wind patterns
        """
        # Extract features for clustering
        spatial_features, distance_matrix = self.create_spatial_features(station_data)
        temporal_patterns = self.extract_temporal_patterns(station_data)

        # Combine features
        feature_matrix = []
        station_names = []

        for station in station_data.keys():
            if station in spatial_features and station in temporal_patterns:
                features = []

                # Spatial features
                spatial = spatial_features[station]
                features.extend([
                    spatial['position_lat'],
                    spatial['position_lon'],
                    spatial['nearby_station_count'],
                    spatial['avg_distance_to_nearby'],
                    spatial['avg_correlation_nearby'],
                    spatial['isolation_index'],
                    spatial['elevation_category']
                ])

                # Temporal features
                temporal = temporal_patterns[station]
                features.extend([
                    temporal['mean_wind'],
                    temporal['std_wind'],
                    temporal['diurnal_amplitude'],
                    temporal['weekly_variability'],
                    temporal['calm_percentage'],
                    temporal['strong_wind_percentage'],
                    temporal['wind_persistence'],
                    temporal['variability_index'],
                    temporal['gust_frequency']
                ])

                feature_matrix.append(features)
                station_names.append(station)

        feature_matrix = np.array(feature_matrix)

        # Normalize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(feature_matrix)

        # Find optimal number of clusters
        silhouette_scores = []
        k_range = range(2, min(8, len(station_names)))

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            cluster_labels = kmeans.fit_predict(features_scaled)
            score = silhouette_score(features_scaled, cluster_labels)
            silhouette_scores.append(score)

        optimal_k = k_range[np.argmax(silhouette_scores)]

        # Perform final clustering
        kmeans = KMeans(n_clusters=optimal_k, random_state=42)
        cluster_labels = kmeans.fit_predict(features_scaled)

        # Organize results
        clusters = {}
        for i, station in enumerate(station_names):
            cluster_id = cluster_labels[i]
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            clusters[cluster_id].append(station)

        return {
            'clusters': clusters,
            'feature_matrix': feature_matrix,
            'feature_names': ['lat', 'lon', 'nearby_count', 'avg_distance', 'avg_correlation',
                            'isolation', 'elevation', 'mean_wind', 'std_wind', 'diurnal_amp',
                            'weekly_var', 'calm_pct', 'strong_pct', 'persistence', 'variability',
                            'gust_freq'],
            'station_names': station_names,
            'cluster_labels': cluster_labels,
            'silhouette_score': silhouette_scores[optimal_k - 2],
            'scaler': scaler
        }

    def detect_anomalous_patterns(self, station_data):
        """
        Detect anomalous wind patterns using isolation forest
        """
        temporal_patterns = self.extract_temporal_patterns(station_data)

        # Create feature matrix for anomaly detection
        anomaly_features = []
        station_names = []

        for station, patterns in temporal_patterns.items():
            features = [
                patterns['mean_wind'],
                patterns['std_wind'],
                patterns['diurnal_amplitude'],
                patterns['variability_index'],
                patterns['gust_frequency'],
                patterns['wind_persistence']
            ]
            anomaly_features.append(features)
            station_names.append(station)

        anomaly_features = np.array(anomaly_features)

        # Detect anomalies
        isolation_forest = IsolationForest(contamination=0.1, random_state=42)
        anomaly_labels = isolation_forest.fit_predict(anomaly_features)

        # Identify anomalous stations
        anomalous_stations = [station_names[i] for i, label in enumerate(anomaly_labels) if label == -1]

        return {
            'anomalous_stations': anomalous_stations,
            'anomaly_scores': isolation_forest.decision_function(anomaly_features),
            'station_names': station_names
        }

    def discover_correlation_networks(self, station_data):
        """
        Discover networks of correlated stations
        """
        stations = list(station_data.keys())
        n_stations = len(stations)

        # Calculate correlation matrix
        correlation_matrix = np.zeros((n_stations, n_stations))

        for i, station1 in enumerate(stations):
            for j, station2 in enumerate(stations):
                if i != j and len(station_data[station1]['wind_speeds']) == len(station_data[station2]['wind_speeds']):
                    corr, _ = pearsonr(station_data[station1]['wind_speeds'],
                                     station_data[station2]['wind_speeds'])
                    correlation_matrix[i, j] = corr if not np.isnan(corr) else 0
                elif i == j:
                    correlation_matrix[i, j] = 1

        # Find highly correlated station pairs
        high_correlation_threshold = 0.7
        correlation_networks = []

        for i in range(n_stations):
            for j in range(i+1, n_stations):
                if correlation_matrix[i, j] > high_correlation_threshold:
                    correlation_networks.append({
                        'station1': stations[i],
                        'station2': stations[j],
                        'correlation': correlation_matrix[i, j],
                        'distance_km': self._calculate_distance(
                            self.stations[stations[i]]['lat'], self.stations[stations[i]]['lon'],
                            self.stations[stations[j]]['lat'], self.stations[stations[j]]['lon']
                        )
                    })

        return {
            'correlation_matrix': correlation_matrix,
            'station_names': stations,
            'high_correlation_pairs': correlation_networks,
            'average_correlation': np.mean(correlation_matrix[correlation_matrix != 1])
        }

    def _calculate_distance(self, lat1, lon1, lat2, lon2):
        """Calculate distance between two points in km"""
        R = 6371  # Earth's radius in km

        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)

        a = (np.sin(dlat/2)**2 +
             np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)

        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        return R * c

    def save_analysis_results(self, results, analysis_name):
        """Save analysis results to S3"""
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as temp_dir:
            results_path = os.path.join(temp_dir, f'{analysis_name}_results.json')

            # Convert numpy arrays to lists for JSON serialization
            serializable_results = self._make_json_serializable(results)

            with open(results_path, 'w') as f:
                json.dump(serializable_results, f, indent=2)

            # Upload to S3
            key = f'pattern-analysis/{analysis_name}_results.json'
            self.s3_client.upload_file(results_path, self.bucket, key)

        return f's3://{self.bucket}/pattern-analysis/{analysis_name}_results.json'

    def _make_json_serializable(self, obj):
        """Convert numpy arrays and other non-serializable objects to JSON-friendly format"""
        if isinstance(obj, dict):
            return {key: self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj

def generate_sample_regional_data():
    """Generate sample regional wind data for pattern analysis"""
    np.random.seed(42)

    # Define station network
    stations = {
        'utah_lake_1': {'lat': 40.1189, 'lon': -111.8854},
        'utah_lake_2': {'lat': 40.2133, 'lon': -111.8237},
        'utah_lake_3': {'lat': 40.3006, 'lon': -111.8237},
        'deer_creek_1': {'lat': 40.4109, 'lon': -111.5214},
        'deer_creek_2': {'lat': 40.4377, 'lon': -111.5001},
        'deer_creek_3': {'lat': 40.4681, 'lon': -111.4814},
        'slc_airport': {'lat': 40.7608, 'lon': -111.8910},
        'park_city': {'lat': 40.9147, 'lon': -111.8801}
    }

    station_data = {}

    # Generate 30 days of hourly data
    hours = 30 * 24
    time_vector = np.arange(hours)

    for station, coords in stations.items():
        lat, lon = coords['lat'], coords['lon']

        # Base wind pattern
        base_wind = 4 + 2 * np.sin(2 * np.pi * time_vector / (24 * 7))  # Weekly cycle

        # Diurnal pattern (stronger in afternoon)
        diurnal = 3 * np.sin(2 * np.pi * time_vector / 24 - np.pi/2)
        diurnal = np.maximum(0, diurnal)  # Only positive contributions

        # Location-specific effects
        if 'utah_lake' in station:
            # Valley station - more thermal effects
            thermal_effect = 2 * np.sin(2 * np.pi * time_vector / 24 - np.pi/3)
            thermal_effect = np.maximum(0, thermal_effect)
            location_effect = thermal_effect + np.random.normal(0, 1, hours)

        elif 'deer_creek' in station:
            # Canyon station - more variable, channeled winds
            canyon_effect = np.random.normal(2, 1.5, hours)
            location_effect = canyon_effect

        elif 'park_city' in station:
            # Mountain station - higher base winds, more variability
            mountain_effect = 3 + np.random.normal(0, 2, hours)
            location_effect = mountain_effect

        else:
            # Valley floor - moderate winds
            location_effect = np.random.normal(1, 1, hours)

        # Combine effects
        wind_speeds = base_wind + diurnal + location_effect + np.random.normal(0, 0.5, hours)
        wind_speeds = np.maximum(0, wind_speeds)  # Ensure non-negative

        station_data[station] = {
            'wind_speeds': wind_speeds.tolist(),
            'coordinates': coords
        }

    return station_data

if __name__ == "__main__":
    # Example usage
    analyzer = RegionalWindPatternDiscovery()

    # Generate sample data
    station_data = generate_sample_regional_data()
    print(f"Generated data for {len(station_data)} stations")

    # Discover station clusters
    cluster_results = analyzer.discover_station_clusters(station_data)
    print(f"\nStation Clusters (Silhouette Score: {cluster_results['silhouette_score']:.3f}):")
    for cluster_id, stations in cluster_results['clusters'].items():
        print(f"Cluster {cluster_id}: {stations}")

    # Detect anomalous patterns
    anomaly_results = analyzer.detect_anomalous_patterns(station_data)
    print(f"\nAnomalous Stations: {anomaly_results['anomalous_stations']}")

    # Discover correlation networks
    correlation_results = analyzer.discover_correlation_networks(station_data)
    print(f"\nHigh Correlation Pairs:")
    for pair in correlation_results['high_correlation_pairs']:
        print(f"{pair['station1']} <-> {pair['station2']}: {pair['correlation']:.3f} (Distance: {pair['distance_km']:.1f}km)")

    print(f"\nAverage regional correlation: {correlation_results['average_correlation']:.3f}")

    # Save results
    # cluster_s3_path = analyzer.save_analysis_results(cluster_results, 'station_clusters')
    # anomaly_s3_path = analyzer.save_analysis_results(anomaly_results, 'anomaly_detection')
    # correlation_s3_path = analyzer.save_analysis_results(correlation_results, 'correlation_networks')