from prefect import flow, task
import subprocess, sys

@task
def generate():
    subprocess.run([sys.executable, "src/generate_data.py"], check=True)

@task
def train():
    subprocess.run([sys.executable, "src/train.py"], check=True)

@flow(name="water-filter-mlops")
def water_filter_flow():
    generate()
    train()

if __name__ == "__main__":
    water_filter_flow()
