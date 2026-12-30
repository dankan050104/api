FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY deploy/risk/requirements.lock /app/
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.lock
COPY src/agent_lab/risk_runtime.py src/agent_lab/loan_domain.py src/agent_lab/loan_trace.py src/agent_lab/companies.json /app/
USER 10001:10001
EXPOSE 9000
ENV AGENT_OBSERVABILITY_ENABLED=true OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false OTEL_PYTHON_LOGGING_AUTO_INSTRUMENTATION_ENABLED=false
ENV OTEL_PYTHON_DISTRO=aws_distro OTEL_PYTHON_CONFIGURATOR=aws_configurator
ENV OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=false OTEL_PYTHON_DISABLED_INSTRUMENTATIONS=httpx,httpx2,boto3,botocore,starlette,fastapi,requests,urllib3,urllib,logging \
    OTEL_METRICS_EXPORTER=none OTEL_LOGS_EXPORTER=none OTEL_BSP_SCHEDULE_DELAY=500
CMD ["opentelemetry-instrument", "python", "risk_runtime.py"]
