#!/bin/bash
set -euo pipefail

# Deploy the pdf2epub service using AWS SAM
# Prerequisites: aws-cli, sam-cli, Docker
#
# Usage:
#   cd service
#   ./deploy.sh                          # first deploy (guided)
#   ./deploy.sh --no-confirm-changeset   # subsequent deploys

STACK_NAME="pdf2epub-service"
REGION="${AWS_DEFAULT_REGION:-us-east-1}"

echo "Building..."
sam build --use-container

echo "Deploying..."
sam deploy \
  --stack-name "$STACK_NAME" \
  --region "$REGION" \
  --capabilities CAPABILITY_IAM \
  --resolve-s3 \
  --resolve-image-repos \
  "$@"

# Print the API URL
echo ""
echo "=== Deployed ==="
aws cloudformation describe-stacks \
  --stack-name "$STACK_NAME" \
  --region "$REGION" \
  --query 'Stacks[0].Outputs[?OutputKey==`ApiUrl`].OutputValue' \
  --output text
