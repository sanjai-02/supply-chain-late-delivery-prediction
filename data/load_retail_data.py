import os

# 1. SET THE DOWNLOAD LOCATION (MUST be done before importing kagglehub)
# We are creating a folder named 'raw_data' right in your project.
project_data_dir = os.path.join(os.getcwd(), 'raw_data')
os.environ['KAGGLEHUB_CACHE'] = project_data_dir

import kagglehub
import pandas as pd

def main():
    print(f"Starting download directly to: {project_data_dir}...")
    
    # 2. DOWNLOAD THE DATASET
    # kagglehub fetches the data and returns the exact final folder path
    dataset_path = kagglehub.dataset_download("evilspirit05/datasupplychain")
    print(f"Download complete! Files saved at: {dataset_path}")
    
    # 3. FIND THE CSV FILE
    print("\nScanning the folder for CSV files...")
    files = os.listdir(dataset_path)
    csv_files = [f for f in files if f.endswith('.csv')]
    
    if not csv_files:
        print("Error: No CSV files were found in the dataset.")
        return

    # Get the exact file path of the first CSV it finds
    target_csv = csv_files[0]
    full_csv_path = os.path.join(dataset_path, target_csv)
    
    # 4. LOAD INTO PANDAS
    print(f"\nLoading '{target_csv}' into Pandas...")
    df = pd.read_csv(full_csv_path, encoding='latin-1')
    
    # 5. VERIFY IT WORKED
    print(f"\nSuccess! Your data is loaded and ready.")
    print(f"Dataset Shape: {df.shape[0]} rows and {df.shape[1]} columns.\n")
    
    print("Here is a peek at the first 3 rows:")
    print(df.head(3))

if __name__ == "__main__":
    main()