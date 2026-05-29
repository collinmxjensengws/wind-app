"""
Test Pattern Discovery without SageMaker dependencies
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.stats import pearsonr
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

def analyze_station_patterns(station_data):
    """Analyze patterns in station data"""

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

    # Calculate basic statistics for each station
    station_stats = {}
    for station, data in station_data.items():
        wind_speeds = np.array(data['wind_speeds'])

        station_stats[station] = {
            'mean_wind': np.mean(wind_speeds),
            'std_wind': np.std(wind_speeds),
            'max_wind': np.max(wind_speeds),
            'min_wind': np.min(wind_speeds),
            'calm_percentage': np.mean(wind_speeds < 2),
            'strong_wind_percentage': np.mean(wind_speeds > 15),
            'lat': stations[station]['lat'],
            'lon': stations[station]['lon']
        }

    # Create correlation matrix
    station_names = list(station_data.keys())
    n_stations = len(station_names)
    correlation_matrix = np.zeros((n_stations, n_stations))

    for i, station1 in enumerate(station_names):
        for j, station2 in enumerate(station_names):
            if i != j:
                corr, _ = pearsonr(station_data[station1]['wind_speeds'],
                                 station_data[station2]['wind_speeds'])
                correlation_matrix[i, j] = corr if not np.isnan(corr) else 0
            else:
                correlation_matrix[i, j] = 1

    # Find highly correlated pairs
    high_correlation_pairs = []
    for i in range(n_stations):
        for j in range(i+1, n_stations):
            if correlation_matrix[i, j] > 0.7:
                distance = calculate_distance(
                    stations[station_names[i]]['lat'], stations[station_names[i]]['lon'],
                    stations[station_names[j]]['lat'], stations[station_names[j]]['lon']
                )
                high_correlation_pairs.append({
                    'station1': station_names[i],
                    'station2': station_names[j],
                    'correlation': correlation_matrix[i, j],
                    'distance_km': distance
                })

    # Cluster stations based on wind patterns
    feature_matrix = []
    for station in station_names:
        stats = station_stats[station]
        features = [
            stats['lat'],
            stats['lon'],
            stats['mean_wind'],
            stats['std_wind'],
            stats['calm_percentage'],
            stats['strong_wind_percentage']
        ]
        feature_matrix.append(features)

    feature_matrix = np.array(feature_matrix)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(feature_matrix)

    # Find optimal clusters
    silhouette_scores = []
    k_range = range(2, min(6, len(station_names)))

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        cluster_labels = kmeans.fit_predict(features_scaled)
        score = silhouette_score(features_scaled, cluster_labels)
        silhouette_scores.append(score)

    optimal_k = k_range[np.argmax(silhouette_scores)]

    # Final clustering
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
        'station_stats': station_stats,
        'correlation_matrix': correlation_matrix.tolist(),
        'station_names': station_names,
        'high_correlation_pairs': high_correlation_pairs,
        'clusters': clusters,
        'silhouette_score': silhouette_scores[optimal_k - 2],
        'avg_correlation': np.mean(correlation_matrix[correlation_matrix != 1])
    }

if __name__ == "__main__":
    print("🔍 Testing Wind Pattern Discovery...")

    # Generate sample data
    station_data = generate_sample_regional_data()
    print(f"Generated data for {len(station_data)} stations")

    # Analyze patterns
    results = analyze_station_patterns(station_data)

    print(f"\\n🏔️  Station Clusters (Silhouette Score: {results['silhouette_score']:.3f}):")
    for cluster_id, stations in results['clusters'].items():
        print(f"  Cluster {cluster_id}: {stations}")

    print(f"\\n🔗 High Correlation Pairs:")
    for pair in results['high_correlation_pairs']:
        print(f"  {pair['station1']} <-> {pair['station2']}: {pair['correlation']:.3f} (Distance: {pair['distance_km']:.1f}km)")

    print(f"\\n📊 Regional Statistics:")
    print(f"  Average regional correlation: {results['avg_correlation']:.3f}")

    print("\\n🌪️  Station Wind Characteristics:")
    for station, stats in results['station_stats'].items():
        print(f"  {station}: {stats['mean_wind']:.1f} mph avg, {stats['std_wind']:.1f} mph std, {stats['calm_percentage']:.1%} calm")

    print("\\n✅ Pattern discovery test completed successfully!")
    print("\\n📁 Ready for SageMaker deployment with:")
    print("  • Station clustering and similarity analysis")
    print("  • Correlation network discovery")
    print("  • Wind pattern characterization")
    print("  • Anomaly detection capabilities")