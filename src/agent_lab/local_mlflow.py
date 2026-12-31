"""WSL専用。ローカルの明示指定時は外部の実験へフォールバックしない。"""
import os
import sys


def local_mlflow():
    if os.getenv("MLFLOW_TRACING_ENABLED", "").lower() != "true":
        return None
    try:
        uri = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
        if uri != "http://127.0.0.1:5000":
            raise ValueError("local URI required")
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment_name=os.environ["MLFLOW_EXPERIMENT_NAME"])
        mlflow.tracing.enable()
        return mlflow
    except Exception as exc:
        print("ローカルMLflow初期化失敗。記録なしで続行", type(exc).__name__, file=sys.stderr)
        return None
