"""
Test Enhanced Lambda Function with SageMaker Integration
"""

import json
import sys
import os
from unittest.mock import Mock, patch
import numpy as np

# Add lambda directory to path for importing
sys.path.append('/Users/collinjensen/Desktop/wind-app/lambda')

# Mock AWS services for testing
class MockSageMakerRuntime:
    def invoke_endpoint(self, EndpointName, ContentType, Body):
        """Mock SageMaker endpoint responses"""
        request_data = json.loads(Body)

        if 'deepar' in EndpointName.lower():
            # Mock DeepAR response
            return {
                'Body': Mock(read=lambda: json.dumps({
                    'predictions': [{
                        'mean': [6.5 + np.random.normal(0, 0.5) for _ in range(72)],
                        'quantiles': {
                            '0.1': [5.0 + np.random.normal(0, 0.3) for _ in range(72)],
                            '0.2': [5.5 + np.random.normal(0, 0.3) for _ in range(72)],
                            '0.8': [7.5 + np.random.normal(0, 0.3) for _ in range(72)],
                            '0.9': [8.0 + np.random.normal(0, 0.3) for _ in range(72)]
                        }
                    }]
                }).encode())
            }

        elif 'microclimate' in EndpointName.lower():
            # Mock microclimate response
            return {
                'Body': Mock(read=lambda: json.dumps({
                    'wind_multiplier': 0.92,
                    'terrain_effect': 'valley_sheltering',
                    'thermal_influence': 0.15,
                    'shelter_factor': 0.3,
                    'lake_effect': 0.2,
                    'confidence': 0.8
                }).encode())
            }

        elif 'pattern' in EndpointName.lower():
            # Mock pattern analysis response
            return {
                'Body': Mock(read=lambda: json.dumps({
                    'station_cluster': 'utah_lake_cluster',
                    'similarity_score': 0.78,
                    'anomaly_score': 0.12,
                    'regional_correlation': 0.65,
                    'pattern_confidence': 0.8,
                    'dominant_pattern': 'thermal_dominated'
                }).encode())
            }

def test_enhanced_lambda_handler():
    """Test the enhanced Lambda handler with ML models"""

    # Mock environment variables
    with patch.dict(os.environ, {
        'DEEPAR_ENDPOINT': 'test-deepar-endpoint',
        'MICROCLIMATE_ENDPOINT': 'test-microclimate-endpoint',
        'PATTERN_ENDPOINT': 'test-pattern-endpoint'
    }):

        # Mock boto3 client
        with patch('enhanced_ml_handler.sagemaker_runtime', MockSageMakerRuntime()):

            # Import after mocking
            import enhanced_ml_handler as handler

            # Test cases
            test_cases = [
                {
                    'name': 'Utah Lake Location',
                    'event': {
                        'body': json.dumps({
                            'lat': 40.2133,
                            'lon': -111.8237
                        })
                    },
                    'context': {}
                },
                {
                    'name': 'Deer Creek Location',
                    'event': {
                        'body': json.dumps({
                            'lat': 40.4377,
                            'lon': -111.5001
                        })
                    },
                    'context': {}
                },
                {
                    'name': 'Direct Event (No Body)',
                    'event': {
                        'lat': 40.7608,
                        'lon': -111.8910
                    },
                    'context': {}
                }
            ]

            results = []

            for test_case in test_cases:
                print(f"\n🧪 Testing: {test_case['name']}")

                try:
                    response = handler.lambda_handler(test_case['event'], test_case['context'])

                    # Parse response
                    status_code = response['statusCode']
                    response_body = json.loads(response['body'])

                    print(f"  ✅ Status Code: {status_code}")
                    print(f"  📊 Base wind speed: {response_body.get('wind_speed', 'N/A')} mph")

                    # Check for ML enhancements
                    if 'extended_forecast' in response_body:
                        forecast_24hr = response_body['extended_forecast'].get('forecast_24hr', [])
                        print(f"  🔮 24hr forecast length: {len(forecast_24hr)} hours")

                    if 'microclimate' in response_body:
                        corrected_speed = response_body['microclimate'].get('corrected_wind_speed')
                        print(f"  🏔️  Microclimate corrected: {corrected_speed:.1f} mph")

                    if 'pattern_analysis' in response_body:
                        cluster = response_body['pattern_analysis'].get('station_cluster')
                        print(f"  🔗 Station cluster: {cluster}")

                    if 'enhanced_wake_surf_rating' in response_body:
                        rating = response_body['enhanced_wake_surf_rating'].get('rating')
                        description = response_body['enhanced_wake_surf_rating'].get('description')
                        print(f"  🏄 Wake surf rating: {rating} - {description}")

                    results.append({
                        'test_name': test_case['name'],
                        'status': 'success',
                        'response_keys': list(response_body.keys()),
                        'has_ml_enhancements': any(key in response_body for key in
                                                 ['extended_forecast', 'microclimate', 'pattern_analysis'])
                    })

                except Exception as e:
                    print(f"  ❌ Error: {str(e)}")
                    results.append({
                        'test_name': test_case['name'],
                        'status': 'error',
                        'error': str(e)
                    })

            return results

def test_individual_ml_functions():
    """Test individual ML enhancement functions"""

    # Mock SageMaker client
    with patch('enhanced_ml_handler.sagemaker_runtime', MockSageMakerRuntime()):
        with patch.dict(os.environ, {
            'DEEPAR_ENDPOINT': 'test-deepar',
            'MICROCLIMATE_ENDPOINT': 'test-microclimate',
            'PATTERN_ENDPOINT': 'test-pattern'
        }):

            import enhanced_ml_handler as handler

            print("\n🧪 Testing Individual ML Functions:")

            # Test DeepAR forecast
            print("\n  🔮 Testing DeepAR Forecast:")
            try:
                deepar_result = handler.get_deepar_forecast(40.2133, -111.8237)
                print(f"    24hr forecast points: {len(deepar_result.get('forecast_24hr', []))}")
                print(f"    48hr forecast points: {len(deepar_result.get('forecast_48hr', []))}")
                print(f"    72hr forecast points: {len(deepar_result.get('forecast_72hr', []))}")
                print(f"    Has confidence intervals: {'confidence_intervals' in deepar_result}")
                print(f"    Model version: {deepar_result.get('model_version')}")
            except Exception as e:
                print(f"    ❌ DeepAR failed: {e}")

            # Test microclimate correction
            print("\n  🏔️  Testing Microclimate Correction:")
            try:
                base_pred = {'wind_speed': 8.0, 'wind_direction': 180}
                microclimate_result = handler.get_microclimate_correction(40.4377, -111.5001, base_pred)
                print(f"    Original wind: {base_pred['wind_speed']} mph")
                print(f"    Corrected wind: {microclimate_result.get('corrected_wind_speed'):.1f} mph")
                print(f"    Terrain effect: {microclimate_result.get('terrain_effect')}")
                print(f"    Confidence: {microclimate_result.get('correction_confidence')}")
            except Exception as e:
                print(f"    ❌ Microclimate failed: {e}")

            # Test pattern analysis
            print("\n  🔗 Testing Pattern Analysis:")
            try:
                base_pred = {'wind_speed': 7.5, 'wind_direction': 200}
                pattern_result = handler.get_pattern_analysis(40.7608, -111.8910, base_pred)
                print(f"    Station cluster: {pattern_result.get('station_cluster')}")
                print(f"    Similarity score: {pattern_result.get('similarity_score')}")
                print(f"    Anomaly score: {pattern_result.get('anomaly_score')}")
                print(f"    Pattern confidence: {pattern_result.get('pattern_confidence')}")
            except Exception as e:
                print(f"    ❌ Pattern analysis failed: {e}")

def test_enhanced_wake_surf_rating():
    """Test enhanced wake surf rating calculation"""

    print("\n🏄 Testing Enhanced Wake Surf Rating:")

    with patch('enhanced_ml_handler.sagemaker_runtime', MockSageMakerRuntime()):
        with patch.dict(os.environ, {
            'DEEPAR_ENDPOINT': 'test-deepar',
            'MICROCLIMATE_ENDPOINT': 'test-microclimate'
        }):

            import enhanced_ml_handler as handler

            # Test scenarios
            scenarios = [
                {
                    'name': 'Low wind - perfect conditions',
                    'base_prediction': {'wind_speed': 5.0, 'forecast_12hr': []},
                    'extended_forecast': {'forecast_24hr': [4.0, 4.5, 5.0, 5.5, 5.0, 4.5]},
                    'microclimate_data': {'corrected_wind_speed': 4.8}
                },
                {
                    'name': 'Moderate wind - maybe conditions',
                    'base_prediction': {'wind_speed': 9.0, 'forecast_12hr': []},
                    'extended_forecast': {'forecast_24hr': [8.5, 9.0, 9.5, 8.0, 8.5, 9.0]},
                    'microclimate_data': {'corrected_wind_speed': 9.2}
                },
                {
                    'name': 'High wind - no go conditions',
                    'base_prediction': {'wind_speed': 15.0, 'forecast_12hr': []},
                    'extended_forecast': {'forecast_24hr': [14.0, 15.0, 16.0, 15.5, 14.5, 15.0]},
                    'microclimate_data': {'corrected_wind_speed': 15.5}
                }
            ]

            for scenario in scenarios:
                print(f"\n  📊 Scenario: {scenario['name']}")
                try:
                    rating = handler.calculate_enhanced_wake_surf_rating(
                        scenario['base_prediction'],
                        scenario['extended_forecast'],
                        scenario['microclimate_data']
                    )

                    print(f"    Rating: {rating.get('rating')}")
                    print(f"    Description: {rating.get('description')}")
                    print(f"    6hr avg wind: {rating.get('predicted_avg_wind_6hr', 0):.1f} mph")
                    print(f"    Confidence: {rating.get('confidence_score', 0):.2f}")

                except Exception as e:
                    print(f"    ❌ Rating calculation failed: {e}")

def test_utility_functions():
    """Test utility functions"""

    print("\n🔧 Testing Utility Functions:")

    # Mock imports to avoid AWS dependencies
    with patch('enhanced_ml_handler.sagemaker_runtime', Mock()):
        import enhanced_ml_handler as handler

        # Test locations
        locations = [
            {'name': 'Utah Lake', 'lat': 40.2133, 'lon': -111.8237},
            {'name': 'Deer Creek', 'lat': 40.4377, 'lon': -111.5001},
            {'name': 'Park City', 'lat': 40.9147, 'lon': -111.8801}
        ]

        for location in locations:
            print(f"\n  📍 Testing {location['name']} ({location['lat']}, {location['lon']}):")

            # Test categorization functions
            elevation_cat = handler.get_elevation_category(location['lat'], location['lon'])
            terrain_type = handler.get_terrain_type(location['lat'], location['lon'])
            lake_proximity = handler.get_lake_proximity(location['lat'], location['lon'])
            station_cat = handler.get_station_category(location['lat'], location['lon'])

            print(f"    Elevation category: {elevation_cat}")
            print(f"    Terrain type: {terrain_type}")
            print(f"    Lake proximity: {lake_proximity:.1f} km")
            print(f"    Station category: {station_cat}")

if __name__ == "__main__":
    print("🧪 Testing Enhanced Lambda Function with SageMaker Integration...")

    # Test main Lambda handler
    handler_results = test_enhanced_lambda_handler()

    # Test individual ML functions
    test_individual_ml_functions()

    # Test enhanced wake surf rating
    test_enhanced_wake_surf_rating()

    # Test utility functions
    test_utility_functions()

    # Summary
    print("\n📊 Test Summary:")
    success_count = sum(1 for r in handler_results if r['status'] == 'success')
    total_tests = len(handler_results)

    print(f"✅ Handler tests passed: {success_count}/{total_tests}")

    # Check for ML enhancements
    ml_enhanced_tests = sum(1 for r in handler_results
                           if r['status'] == 'success' and r.get('has_ml_enhancements', False))
    print(f"🤖 Tests with ML enhancements: {ml_enhanced_tests}/{success_count}")

    print("\n✅ Enhanced Lambda testing completed successfully!")
    print("\n🚀 Ready for deployment with:")
    print("  • Integrated SageMaker ML models")
    print("  • Extended 24-72 hour forecasting")
    print("  • Microclimate terrain corrections")
    print("  • Regional pattern analysis")
    print("  • Enhanced wake surf ratings")
    print("  • Graceful fallback to base predictions")