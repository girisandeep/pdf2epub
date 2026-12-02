FROM public.ecr.aws/lambda/python:3.12-arm64

# Install Python dependencies
RUN pip install --no-cache-dir pymupdf>=1.24 boto3>=1.34 stripe>=8.0

# Copy the pdf2epub package
COPY pdf2epub/ ${LAMBDA_TASK_ROOT}/pdf2epub/

# Copy Lambda handlers
COPY service/handler.py ${LAMBDA_TASK_ROOT}/
COPY service/stripe_webhook.py ${LAMBDA_TASK_ROOT}/

CMD ["handler.do_convert"]
