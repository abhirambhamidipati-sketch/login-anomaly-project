import os, sys, json, subprocess, datetime, pathlib

def run(cmd, cwd='.'):
    print(f'▶ Running: {cmd}')
    res = subprocess.run(cmd, shell=True, cwd=cwd)
    if res.returncode != 0:
        print(f'❌ Failed: {cmd}')
        sys.exit(res.returncode)

def main():
    outdir = pathlib.Path('models') / f"auto_train_manual_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    outdir.mkdir(parents=True, exist_ok=True)
    job_file = outdir / 'job.json'

    job_info = {"status": "started", "run_id": outdir.name, "steps": []}
    job_file.write_text(json.dumps(job_info))

    try:
        # 1. Feature engineering (base auth logs)
        run('python src/feature_engineering.py')

        # 2. Parse other domains
        run('python src/parse_additional_domains.py')

        # 3. Merge features
        run('python src/merge_features_full.py')

        # 4. Train CV models
        run('python src/cv_group_iforest.py')
        run('python src/cv_autoencoder.py')

        # 5. Ensemble
        run('python src/train_ensemble.py')

        # 6. Evaluate
        run('python src/evaluate.py')

        # Update job info
        job_info["status"] = "done"
        job_info["completed_at"] = datetime.datetime.now().isoformat()
        job_file.write_text(json.dumps(job_info, indent=2))

        (outdir / 'done.txt').write_text('ok')
        print(f"✅ Auto-train pipeline completed. Results in: {outdir}")

    except Exception as e:
        job_info["status"] = "failed"
        job_info["error"] = str(e)
        job_file.write_text(json.dumps(job_info, indent=2))
        print(f"❌ Auto-train failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
