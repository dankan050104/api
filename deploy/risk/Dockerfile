FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY deploy/risk/requirements.lock /app/
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.lock
COPY src/agent_lab/risk_runtime.py src/agent_lab/loan_domain.py src/agent_lab/loan_trace.py src/agent_lab/companies.json /app/
USER 10001:10001
EXPOSE 9000
CMD ["python", "risk_runtime.py"]
