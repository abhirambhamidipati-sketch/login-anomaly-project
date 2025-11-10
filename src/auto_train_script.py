#!/usr/bin/env python3
# src/auto_train_script.py
"""
Smart Auto-Train Orchestrator
- Usage: python src/auto_train_script.py --outdir models/auto_train_manual_YYYYMMDD_HHMMSS [--force]
- Features:
  * per-stage stdout/stderr logs
  * skip stages when outputs exist (resume)
  * --force to rerun stages
  * writes job.json with detailed per-stage timing/status/log paths
  * writes done.txt or failed.txt
"""
import sys, os, json, time, subprocess, argparse, traceback, pathlib
from datetime import datetime

PY = sys.executable

STAGES = [
    {
        "name": "feature_engineering",
        "cmd": [PY, "src/feature_engineering.py"],
        "outputs": ["data/features_user_day.parquet"]
    },
    {
        "name": "parse_additional_domains",
        "cmd": [PY, "src/parse_additional_domains.py"],
        "outputs": ["data/proc_user_day.parquet", "data/flows_computer_day.parquet", "data/dns_computer_day.parquet"]
    },
    {
        "name": "merge_features",
        "cmd": [PY, "src/merge_features_full.py"],
        "outputs": ["data/features_user_day_full.parquet"]
    },
    {
        "name": "cv_iforest",
        "cmd": [PY, "src/cv_group_iforest.py"],
        "outputs": ["models/cv_group_if/if_group_final.joblib", "models/cv_group_if/scaler_group_final.joblib"]
    },
    {
        "name": "cv_autoencoder",
        "cmd": [PY, "src/cv_autoencoder.py"],
        "outputs": ["models/cv_ae/ae_final.pth", "models/cv_ae/scaler_ae_final.joblib", "data/ae_recon_error_user_day.parquet"]
    },
    {
        "name": "train_ensemble",
        "cmd": [PY, "src/train_ensemble.py"],
        "outputs": ["data/anomaly_scores_ensemble.parquet", "models/ensemble/manifest.json"]
    },
    {
        "name": "evaluate",
        "cmd": [PY, "src/evaluate.py"],
        "outputs": ["plots/ensemble_metrics.json"]
    }
]

def any_missing(output_list):
    for p in output_list:
        if not os.path.exists(p):
            return True
    return False

def run_stage(stage, log_dir, force=False):
    name = stage["name"]
    cmd = stage["cmd"]
    outputs = stage.get("outputs", [])
    log_path = os.path.join(log_dir, f"{name}.log")
    err_path = os.path.join(log_dir, f"{name}.err.log")
    start = time.time()

    # Check outputs
    if (not force) and (not any_missing(outputs)):
        duration = time.time() - start
        return {
            "name": name,
            "skipped": True,
            "cmd": cmd,
            "outputs": outputs,
            "log": log_path,
            "err_log": err_path,
            "duration": duration,
            "returncode": 0
        }

    # Run the command, capture stdout/stderr to files
    with open(log_path, "wb") as outf, open(err_path, "wb") as errf:
        print(f"▶ Running stage: {name}  (log -> {log_path})")
        proc = subprocess.Popen(cmd, stdout=outf, stderr=errf, cwd=os.getcwd())
        proc.wait()
        rc = proc.returncode

    duration = time.time() - start
    return {
        "name": name,
        "skipped": False,
        "cmd": cmd,
        "outputs": outputs,
        "log": log_path,
        "err_log": err_path,
        "duration": duration,
        "returncode": rc
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=False, help="Output job dir", default=None)
    parser.add_argument("--force", action="store_true", help="Force rerun of all stages")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = pathlib.Path(args.outdir) if args.outdir else pathlib.Path("models") / f"auto_train_{timestamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    log_dir = outdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    job_file = outdir / "job.json"

    job = {
        "run_id": outdir.name,
        "started_at": datetime.now().isoformat(),
        "force": bool(args.force),
        "stages": []
    }
    job_file.write_text(json.dumps(job, indent=2))

    try:
        for stage in STAGES:
            res = run_stage(stage, str(log_dir), force=args.force)
            job["stages"].append(res)
            job_file.write_text(json.dumps(job, indent=2))

            # If a stage failed (non-zero returncode) — stop and mark failure
            if not res.get("skipped", False) and res.get("returncode", 0) != 0:
                job["status"] = "failed"
                job["failed_stage"] = res["name"]
                job["ended_at"] = datetime.now().isoformat()
                job_file.write_text(json.dumps(job, indent=2))
                # create a failure marker
                (outdir / "failed.txt").write_text(f"Stage {res['name']} failed. See logs in {log_dir}")
                print(f"❌ Stage {res['name']} failed. See logs: {res['err_log']}")
                sys.exit(res["returncode"])

        # All stages done
        job["status"] = "done"
        job["ended_at"] = datetime.now().isoformat()
        job_file.write_text(json.dumps(job, indent=2))
        (outdir / "done.txt").write_text("ok")
        print(f"✅ Auto-train completed successfully. Results in {outdir}")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["traceback"] = traceback.format_exc()
        job["ended_at"] = datetime.now().isoformat()
        job_file.write_text(json.dumps(job, indent=2))
        (outdir / "failed.txt").write_text("exception")
        print("❌ Exception during auto-train. See job.json for details.")
        raise

if __name__ == '__main__':
    main()
