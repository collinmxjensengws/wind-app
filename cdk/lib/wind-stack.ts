import * as cdk from 'aws-cdk-lib';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as cloudfront from 'aws-cdk-lib/aws-cloudfront';
import * as origins from 'aws-cdk-lib/aws-cloudfront-origins';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as apigateway from 'aws-cdk-lib/aws-apigateway';
import * as sagemaker from 'aws-cdk-lib/aws-sagemaker';
import * as iam from 'aws-cdk-lib/aws-iam';
import { Construct } from 'constructs';

export class WindStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    // S3 bucket for model artifacts
    const modelBucket = new s3.Bucket(this, 'WindModelBucket', {
      bucketName: `wind-model-${this.account}-${this.region}`,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: true,
      cors: [{
        allowedHeaders: ['*'],
        allowedMethods: [s3.HttpMethods.GET, s3.HttpMethods.PUT, s3.HttpMethods.POST],
        allowedOrigins: ['*'],
      }],
    });

    // S3 bucket for frontend
    const frontendBucket = new s3.Bucket(this, 'WindFrontendBucket', {
      bucketName: `wind-frontend-${this.account}-${this.region}`,
      websiteIndexDocument: 'index.html',
      websiteErrorDocument: 'index.html',
      publicReadAccess: true,
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ACLS,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: true,
      cors: [{
        allowedHeaders: ['*'],
        allowedMethods: [s3.HttpMethods.GET],
        allowedOrigins: ['*'],
      }],
    });

    // CloudFront distribution for frontend
    const distribution = new cloudfront.Distribution(this, 'WindDistribution', {
      defaultBehavior: {
        origin: new origins.S3Origin(frontendBucket),
        viewerProtocolPolicy: cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
        cachePolicy: cloudfront.CachePolicy.CACHING_DISABLED,
      },
      defaultRootObject: 'index.html',
      errorResponses: [
        {
          httpStatus: 403,
          responseHttpStatus: 200,
          responsePagePath: '/index.html',
          ttl: cdk.Duration.minutes(5),
        },
        {
          httpStatus: 404,
          responseHttpStatus: 200,
          responsePagePath: '/index.html',
          ttl: cdk.Duration.minutes(5),
        },
      ],
    });

    // Lambda function for predictions
    const predictionLambda = new lambda.Function(this, 'WindPredictionLambda', {
      runtime: lambda.Runtime.PYTHON_3_11,
      code: lambda.Code.fromAsset('../lambda'),
      handler: 'handler.lambda_handler',
      timeout: cdk.Duration.seconds(30),
      memorySize: 512,
      environment: {
        MODEL_BUCKET: modelBucket.bucketName,
      },
    });

    // Grant Lambda permissions to read from model bucket
    modelBucket.grantRead(predictionLambda);

    // API Gateway for Lambda
    const api = new apigateway.RestApi(this, 'WindApi', {
      restApiName: 'Wind Interpolation API',
      defaultCorsPreflightOptions: {
        allowOrigins: apigateway.Cors.ALL_ORIGINS,
        allowMethods: apigateway.Cors.ALL_METHODS,
        allowHeaders: ['Content-Type', 'X-Amz-Date', 'Authorization', 'X-Api-Key'],
      },
    });

    // Add predict endpoint
    const predictResource = api.root.addResource('predict');
    predictResource.addMethod('POST', new apigateway.LambdaIntegration(predictionLambda));

    // SageMaker execution role
    const sagemakerRole = new iam.Role(this, 'SageMakerRole', {
      assumedBy: new iam.ServicePrincipal('sagemaker.amazonaws.com'),
      managedPolicies: [
        iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonSageMakerFullAccess'),
      ],
    });

    // Grant SageMaker role access to model bucket
    modelBucket.grantReadWrite(sagemakerRole);

    // SageMaker notebook instance
    const notebook = new sagemaker.CfnNotebookInstance(this, 'WindNotebook', {
      instanceType: 'ml.t3.medium',
      roleArn: sagemakerRole.roleArn,
      notebookInstanceName: 'wind-interpolation-notebook',
      defaultCodeRepository: undefined,
    });

    // Outputs
    new cdk.CfnOutput(this, 'ApiUrl', {
      value: api.url,
      description: 'API Gateway URL',
    });

    new cdk.CfnOutput(this, 'FrontendBucket', {
      value: frontendBucket.bucketName,
      description: 'Frontend S3 bucket name',
    });

    new cdk.CfnOutput(this, 'DistId', {
      value: distribution.distributionId,
      description: 'CloudFront Distribution ID',
    });

    new cdk.CfnOutput(this, 'FrontendUrl', {
      value: `https://${distribution.domainName}`,
      description: 'CloudFront URL for frontend',
    });

    new cdk.CfnOutput(this, 'ModelBucket', {
      value: modelBucket.bucketName,
      description: 'Model S3 bucket name',
    });

    new cdk.CfnOutput(this, 'NotebookName', {
      value: notebook.notebookInstanceName || 'wind-interpolation-notebook',
      description: 'SageMaker notebook instance name',
    });
  }
}