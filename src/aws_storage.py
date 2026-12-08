
import hashlib
import tempfile
from pathlib import Path

import boto3
from moto import mock_aws


ROOT = Path(__file__).resolve().parents[1]

BUCKET = "industrial-ai-copilot-artifacts"

ARTIFACTS = {
    "models/xgboost_model.pkl":
        "models/xgboost_model.pkl",

    "models/vision_model.pkl":
        "models/vision_model.pkl",

    "metrics/process_metrics.json":
        "models/metrics.json",

    "metrics/vision_metrics.json":
        "models/vision_metrics.json",

    "predictions/optimization_result.csv":
        "models/optimization_result.csv",

    "predictions/vision_predictions.csv":
        "models/vision_predictions.csv"
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def run_storage_demo():

    results = []

    with mock_aws():

        s3 = boto3.client(
            "s3",
            region_name="us-east-1",
            endpoint_url="https://s3.amazonaws.com"
        )

        s3.create_bucket(Bucket=BUCKET)

        s3.put_bucket_versioning(
            Bucket=BUCKET,
            VersioningConfiguration={
                "Status": "Enabled"
            }
        )

        print("[S3 Bucket Created]")
        print(BUCKET)

        for key, relative_path in ARTIFACTS.items():

            path = ROOT / relative_path

            if not path.is_file():

                raise FileNotFoundError(path)

            s3.upload_file(
                str(path),
                BUCKET,
                key
            )

            print("[Uploaded]", key)

            with tempfile.TemporaryDirectory() as tmp:

                downloaded = Path(tmp) / path.name

                s3.download_file(
                    BUCKET,
                    key,
                    str(downloaded)
                )

                verified = (
                    sha256(path) == sha256(downloaded)
                )

                assert verified, key

            metadata = s3.head_object(
                Bucket=BUCKET,
                Key=key
            )

            results.append({
                "artifact": key,
                "size_kb": round(
                    metadata["ContentLength"] / 1024, 2
                ),
                "version_id": metadata.get("VersionId"),
                "integrity": "PASS"
            })

        objects = s3.list_objects_v2(
            Bucket=BUCKET
        )

        print("\n[S3 Artifact List]")

        for obj in objects.get("Contents", []):

            print(obj["Key"], obj["Size"], "bytes")

        print("\n[Integrity Test: PASS]")
        print("[AWS S3 Mock Test: PASS]")

    return results


if __name__ == "__main__":

    run_storage_demo()
