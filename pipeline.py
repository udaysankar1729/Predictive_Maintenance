# This Python script automates the full ML pipeline inside GitHub Actions
import os
import subprocess

def run_command(command):
    print(f"Executing: {command}")
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        raise Exception(f"Command failed: {command}")
    print(result.stdout)

if __name__ == "__main__":
    print("--- Starting Machine Learning Pipeline --- ")
    
    # In a typical GitHub Actions environment, we execute our training process
    # We verify that files exist and then trigger the steps.
    print("Starting pipeline steps...")
