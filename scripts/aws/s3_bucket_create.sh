#!/usr/bin/env bash
# Origin: copied from Lab 2/Lab 3 scripts/aws/s3_bucket_create.sh.

aws s3 mb s3://${DCP_BUCKET_NAME} --region ${REGION}
aws s3 mb s3://${DCP_BUCKET_NAME}/${DCP_FOLDER_NAME}/
aws s3 mb s3://${LOGS_BUCKET_NAME}/${LOGS_FOLDER_NAME}/ --region ${REGION}

touch LOGS_FILES_GO_HERE.txt
aws s3 cp LOGS_FILES_GO_HERE.txt s3://${LOGS_BUCKET_NAME}/${LOGS_FOLDER_NAME}/
