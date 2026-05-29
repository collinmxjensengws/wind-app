import * as cdk from 'aws-cdk-lib';
import * as sagemaker from 'aws-cdk-lib/aws-sagemaker';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as s3 from 'aws-cdk-lib/aws-s3';
import { Construct } from 'constructs';

export class SageMakerWindPredictionStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    // S3 bucket for ML artifacts
    const mlBucket = new s3.Bucket(this, 'WindMLBucket', {
      bucketName: `wind-ml-artifacts-${this.account}`,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: true,
    });

    // SageMaker execution role
    const sagemakerRole = new iam.Role(this, 'SageMakerExecutionRole', {
      assumedBy: new iam.ServicePrincipal('sagemaker.amazonaws.com'),
      managedPolicies: [
        iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonSageMakerFullAccess'),
      ],
      inlinePolicies: {
        S3Access: new iam.PolicyDocument({
          statements: [
            new iam.PolicyStatement({
              effect: iam.Effect.ALLOW,
              actions: [
                's3:GetObject',
                's3:PutObject',
                's3:DeleteObject',
                's3:ListBucket',
              ],
              resources: [
                mlBucket.bucketArn,
                `${mlBucket.bucketArn}/*`,
              ],
            }),
          ],
        }),
      },
    });

    // Model configurations
    const modelConfigs = [
      {
        name: 'DeepARWindForecast',
        description: 'Enhanced 72-hour wind forecasting',
        instanceType: 'ml.m5.large',
      },
      {
        name: 'MicroclimateCorrection',
        description: 'Lake-specific microclimate models',
        instanceType: 'ml.t2.medium',
      },
      {
        name: 'PatternDiscovery',
        description: 'Regional wind pattern analysis',
        instanceType: 'ml.t2.medium',
      },
    ];

    // Create SageMaker models (placeholder - actual models would be created after training)
    modelConfigs.forEach(config => {
      new cdk.CfnOutput(this, `${config.name}Placeholder`, {
        value: `Placeholder for ${config.name} model endpoint`,
        description: `${config.description} - Deploy after training completion`,
      });
    });

    // Outputs
    new cdk.CfnOutput(this, 'MLBucketName', {
      value: mlBucket.bucketName,
      description: 'S3 bucket for ML artifacts',
    });

    new cdk.CfnOutput(this, 'SageMakerRoleArn', {
      value: sagemakerRole.roleArn,
      description: 'SageMaker execution role ARN',
    });
  }
}