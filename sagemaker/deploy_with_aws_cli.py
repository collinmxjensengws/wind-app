#!/usr/bin/env python3
"""
Deploy SageMaker Models using AWS CLI
"""

import subprocess
import json
import time
from datetime import datetime

def run_command(cmd):
    """Run a command and return the result"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"❌ Command failed: {cmd}")
            print(f"Error: {result.stderr}")
            return None
        return result.stdout.strip()
    except Exception as e:
        print(f"❌ Exception running command: {e}")
        return None

def create_microclimate_model():
    """Create and deploy microclimate model"""

    print("🏔️ Creating microclimate model...")

    # Model name with timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    model_name = f"wind-microclimate-model-{timestamp}"

    # Create model
    model_config = {
        "ModelName": model_name,
        "PrimaryContainer": {
            "Image": "246618743249.dkr.ecr.us-east-2.amazonaws.com/sagemaker-scikit-learn:1.0-1-cpu-py3",
            "ModelDataUrl": "s3://wind-ml-pipeline-893410593349/ml-code/microclimate-model.zip",
            "Environment": {
                "SAGEMAKER_PROGRAM": "lake_specific_models.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/code"
            }
        },
        "ExecutionRoleArn": "arn:aws:iam::893410593349:role/SageMakerExecutionRole-WindApp"
    }

    # Write model config to file
    with open("model-config.json", "w") as f:
        json.dump(model_config, f)

    # Create model
    cmd = f"aws sagemaker create-model --cli-input-json file://model-config.json --region us-east-2"
    result = run_command(cmd)

    if result is None:
        print("❌ Failed to create model")
        return None

    print(f"✅ Created model: {model_name}")

    # Create endpoint configuration
    endpoint_config_name = f"wind-microclimate-config-{timestamp}"
    endpoint_config = {
        "EndpointConfigName": endpoint_config_name,
        "ProductionVariants": [
            {
                "VariantName": "primary",
                "ModelName": model_name,
                "InitialInstanceCount": 1,
                "InstanceType": "ml.t2.medium",
                "InitialVariantWeight": 1.0
            }
        ]
    }

    with open("endpoint-config.json", "w") as f:
        json.dump(endpoint_config, f)

    cmd = f"aws sagemaker create-endpoint-config --cli-input-json file://endpoint-config.json --region us-east-2"
    result = run_command(cmd)

    if result is None:
        print("❌ Failed to create endpoint configuration")
        return None

    print(f"✅ Created endpoint config: {endpoint_config_name}")

    # Create endpoint
    endpoint_name = f"wind-microclimate-endpoint-{timestamp}"
    endpoint_config = {
        "EndpointName": endpoint_name,
        "EndpointConfigName": endpoint_config_name
    }

    with open("create-endpoint.json", "w") as f:
        json.dump(endpoint_config, f)

    cmd = f"aws sagemaker create-endpoint --cli-input-json file://create-endpoint.json --region us-east-2"
    result = run_command(cmd)

    if result is None:
        print("❌ Failed to create endpoint")
        return None

    print(f"✅ Creating endpoint: {endpoint_name}")
    print("   This will take 5-10 minutes to complete...")

    return {
        "model_name": model_name,
        "endpoint_config_name": endpoint_config_name,
        "endpoint_name": endpoint_name
    }

def wait_for_endpoint(endpoint_name):
    """Wait for endpoint to be in service"""
    print(f"⏳ Waiting for endpoint {endpoint_name} to be in service...")

    max_attempts = 30  # 15 minutes max wait
    for attempt in range(max_attempts):
        cmd = f"aws sagemaker describe-endpoint --endpoint-name {endpoint_name} --region us-east-2"
        result = run_command(cmd)

        if result:
            endpoint_info = json.loads(result)
            status = endpoint_info.get("EndpointStatus")

            if status == "InService":
                print(f"✅ Endpoint {endpoint_name} is now in service!")
                return True
            elif status == "Failed":
                print(f"❌ Endpoint {endpoint_name} failed to deploy")
                return False
            else:
                print(f"   Status: {status} (attempt {attempt + 1}/{max_attempts})")
                time.sleep(30)  # Wait 30 seconds
        else:
            print(f"   Failed to get endpoint status (attempt {attempt + 1}/{max_attempts})")
            time.sleep(30)

    print(f"❌ Timeout waiting for endpoint {endpoint_name}")
    return False

def update_lambda_environment_variables(endpoint_name):
    """Update Lambda function with SageMaker endpoint name"""

    print(f"⚡ Updating Lambda environment variables...")

    # Check if Lambda function exists
    cmd = "aws lambda get-function --function-name wind-prediction --region us-east-2"
    result = run_command(cmd)

    if result is None:
        print("⚠️  Lambda function 'wind-prediction' not found. Skipping environment variable update.")
        print("   Please update manually or deploy Lambda function first.")
        return False

    # Update environment variables
    env_vars = {
        "Variables": {
            "MICROCLIMATE_ENDPOINT": endpoint_name,
            "DEEPAR_ENDPOINT": "deepar-endpoint-placeholder",
            "PATTERN_ENDPOINT": "pattern-endpoint-placeholder"
        }
    }

    with open("lambda-env-vars.json", "w") as f:
        json.dump(env_vars, f)

    cmd = f"aws lambda update-function-configuration --function-name wind-prediction --environment file://lambda-env-vars.json --region us-east-2"
    result = run_command(cmd)

    if result:
        print(f"✅ Updated Lambda environment variables")
        return True
    else:
        print(f"❌ Failed to update Lambda environment variables")
        return False

def deploy_enhanced_lambda():
    """Deploy enhanced Lambda function"""

    print("⚡ Deploying enhanced Lambda function...")

    # Check if we have the enhanced handler
    import os
    lambda_path = "/Users/collinjensen/Desktop/wind-app/lambda/enhanced_ml_handler.py"

    if not os.path.exists(lambda_path):
        print("❌ Enhanced Lambda handler not found")
        return False

    # Create deployment package
    print("   Creating deployment package...")

    # Go to lambda directory and create zip
    old_cwd = os.getcwd()
    os.chdir("/Users/collinjensen/Desktop/wind-app/lambda")

    # Create a simple deployment package
    cmd = "zip -r enhanced-lambda.zip enhanced_ml_handler.py boto3/ botocore/ dateutil/ jmespath/ s3transfer/ six.py urllib3/"
    result = run_command(cmd)

    if result is None:
        print("❌ Failed to create deployment package")
        os.chdir(old_cwd)
        return False

    # Update function code
    cmd = "aws lambda update-function-code --function-name wind-prediction --zip-file fileb://enhanced-lambda.zip --region us-east-2"
    result = run_command(cmd)

    os.chdir(old_cwd)

    if result:
        print("✅ Enhanced Lambda function deployed")

        # Update handler
        cmd = "aws lambda update-function-configuration --function-name wind-prediction --handler enhanced_ml_handler.lambda_handler --region us-east-2"
        result2 = run_command(cmd)

        if result2:
            print("✅ Updated Lambda handler to enhanced_ml_handler.lambda_handler")
            return True
        else:
            print("❌ Failed to update handler")
            return False
    else:
        print("❌ Failed to deploy enhanced Lambda")
        return False

def main():
    """Main deployment function"""

    print("🚀 Starting SageMaker ML Pipeline Deployment...")
    print("=" * 60)

    deployment_results = []

    # Deploy microclimate model
    microclimate_result = create_microclimate_model()
    if microclimate_result:
        deployment_results.append(microclimate_result)

        # Wait for endpoint to be ready
        if wait_for_endpoint(microclimate_result["endpoint_name"]):

            # Update Lambda environment variables
            if update_lambda_environment_variables(microclimate_result["endpoint_name"]):

                # Deploy enhanced Lambda
                if deploy_enhanced_lambda():
                    print("\n🎉 Deployment completed successfully!")
                else:
                    print("\n⚠️  Deployment partially completed - Lambda deployment failed")
            else:
                print("\n⚠️  Deployment partially completed - Lambda environment update failed")
        else:
            print("\n❌ Deployment failed - Endpoint not ready")
    else:
        print("\n❌ Deployment failed - Could not create model")

    print("\n" + "=" * 60)
    print("📊 Deployment Summary:")

    if deployment_results:
        for result in deployment_results:
            print(f"✅ Model: {result['model_name']}")
            print(f"✅ Endpoint Config: {result['endpoint_config_name']}")
            print(f"✅ Endpoint: {result['endpoint_name']}")

    print("\n🔗 Next Steps:")
    print("1. Test the enhanced Lambda function")
    print("2. Deploy DeepAR and Pattern Discovery models")
    print("3. Update frontend to use enhanced predictions")
    print("4. Monitor SageMaker endpoints")

    # Cleanup temporary files
    import os
    for temp_file in ["model-config.json", "endpoint-config.json", "create-endpoint.json", "lambda-env-vars.json"]:
        if os.path.exists(temp_file):
            os.remove(temp_file)

if __name__ == "__main__":
    main()