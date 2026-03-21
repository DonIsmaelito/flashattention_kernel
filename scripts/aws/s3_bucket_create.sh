#!/usr/bin/env bash
# Copied from lab

aws s3 mb s3://${DCP_BUCKET_NAME} --region ${REGION}
aws s3 mb s3://${DCP_BUCKET_NAME}/${DCP_FOLDER_NAME}/
aws s3 mb s3://${LOGS_BUCKET_NAME}/${LOGS_FOLDER_NAME}/ --region ${REGION}

touch LOGS_FILES_GO_HERE.txt
aws s3 cp LOGS_FILES_GO_HERE.txt s3://${LOGS_BUCKET_NAME}/${LOGS_FOLDER_NAME}/
