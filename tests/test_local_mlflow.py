import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/agent_lab"))
from local_mlflow import local_mlflow


class LocalTest(unittest.TestCase):
    def test_destination(self):
        sdk = Mock()
        env = dict(MLFLOW_TRACING_ENABLED="true", MLFLOW_TRACKING_URI="http://127.0.0.1:5000",
                   MLFLOW_EXPERIMENT_NAME="api-learning", AGENT_EXPERIMENT_ID="123")
        with patch.dict(sys.modules, mlflow=sdk), patch.dict(os.environ,env):
            self.assertIs(local_mlflow(),sdk)
            sdk.set_tracking_uri.assert_called_once_with(env["MLFLOW_TRACKING_URI"])
            sdk.set_experiment.assert_called_once_with(experiment_name="api-learning")
            os.environ["MLFLOW_TRACING_ENABLED"]="false"
            self.assertIsNone(local_mlflow())
            os.environ["MLFLOW_TRACING_ENABLED"]="true"
            os.environ["MLFLOW_TRACKING_URI"]="databricks"
            self.assertIsNone(local_mlflow())
            sdk.set_tracking_uri.assert_called_once()
