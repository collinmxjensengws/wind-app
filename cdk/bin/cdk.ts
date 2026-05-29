#!/usr/bin/env node
import 'source-map-support/register';
import * as cdk from 'aws-cdk-lib';
import { WindStack } from '../lib/wind-stack';

const app = new cdk.App();
new WindStack(app, 'WindStack', {
  env: {
    account: '893410593349',
    region: 'us-east-2'
  },
});