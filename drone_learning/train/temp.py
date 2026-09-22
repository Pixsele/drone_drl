import os
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://192.168.88.115:9000"
os.environ["AWS_ACCESS_KEY_ID"] = "mlflow"
os.environ["AWS_SECRET_ACCESS_KEY"] = "mlflowflow"

import mlflow
mlflow.set_tracking_uri("http://192.168.88.115:5000")

with mlflow.start_run(run_id="42f1d3627d104901bbe3ae615c87e006"):
    mlflow.log_artifact(r"./models/Object_Random_20_08_2026__14-24-33/model_interrupted.zip")