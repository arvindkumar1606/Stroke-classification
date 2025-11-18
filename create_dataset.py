import os

# This is the full dataset stored as a multiline string.
# This method is robust and avoids copy-paste issues.
csv_data = """signal_id,value,label
normal_01,50.5,0
normal_01,51.2,0
normal_01,52.1,0
normal_01,51.8,0
normal_01,50.9,0
normal_01,50.1,0
normal_01,50.8,0
normal_01,51.5,0
normal_01,52.3,0
normal_01,51.9,0
normal_02,55.2,0
normal_02,54.8,0
normal_02,55.5,0
normal_02,56.1,0
normal_02,55.4,0
normal_02,54.9,0
normal_02,55.6,0
normal_02,56.3,0
normal_02,55.7,0
normal_02,55.1,0
normal_03,48.1,0
normal_03,48.9,0
normal_03,49.5,0
normal_03,48.8,0
normal_03,48.2,0
normal_03,48.7,0
normal_03,49.8,0
normal_03,49.1,0
normal_03,48.4,0
normal_03,48.9,0
normal_04,52.5,0
normal_04,53.1,0
normal_04,52.8,0
normal_04,53.4,0
normal_04,52.9,0
normal_04,53.0,0
normal_04,52.7,0
normal_04,53.3,0
normal_04,52.6,0
normal_04,53.2,0
normal_05,50.1,0
normal_05,49.8,0
normal_05,50.3,0
normal_05,50.0,0
normal_05,49.7,0
normal_05,50.2,0
normal_05,50.5,0
normal_05,49.9,0
normal_05,50.1,0
normal_05,50.4,0
hemorrhagic_01,45.5,1
hemorrhagic_01,65.2,1
hemorrhagic_01,30.1,1
hemorrhagic_01,75.8,1
hemorrhagic_01,25.9,1
hemorrhagic_01,80.1,1
hemorrhagic_01,40.8,1
hemorrhagic_01,20.5,1
hemorrhagic_01,95.3,1
hemorrhagic_01,50.9,1
hemorrhagic_02,50.1,1
hemorrhagic_02,22.7,1
hemorrhagic_02,88.4,1
hemorrhagic_02,33.9,1
hemorrhagic_02,77.2,1
hemorrhagic_02,19.8,1
hemorrhagic_02,91.3,1
hemorrhagic_02,42.1,1
hemorrhagic_02,15.6,1
hemorrhagic_02,68.9,1
hemorrhagic_03,60.2,1
hemorrhagic_03,10.5,1
hemorrhagic_03,99.9,1
hemorrhagic_03,25.1,1
hemorrhagic_03,85.4,1
hemorrhagic_03,18.7,1
hemorrhagic_03,92.3,1
hemorrhagic_03,33.8,1
hemorrhagic_03,78.2,1
hemorrhagic_03,45.1,1
hemorrhagic_04,35.7,1
hemorrhagic_04,82.1,1
hemorrhagic_04,15.3,1
hemorrhagic_04,95.0,1
hemorrhagic_04,22.8,1
hemorrhagic_04,78.5,1
hemorrhagic_04,40.1,1
hemorrhagic_04,18.9,1
hemorrhagic_04,88.2,1
hemorrhagic_04,55.6,1
hemorrhagic_05,65.0,1
hemorrhagic_05,20.2,1
hemorrhagic_05,91.8,1
hemorrhagic_05,33.3,1
hemorrhagic_05,72.4,1
hemorrhagic_05,28.9,1
hemorrhagic_05,85.1,1
hemorrhagic_05,12.7,1
hemorrhagic_05,99.1,1
hemorrhagic_05,50.0,1
ischemic_01,60.2,2
ischemic_01,61.1,2
ischemic_01,60.8,2
ischemic_01,25.3,2
ischemic_01,24.9,2
ischemic_01,25.5,2
ischemic_01,60.7,2
ischemic_01,61.4,2
ischemic_01,60.9,2
ischemic_01,61.6,2
ischemic_02,58.8,2
ischemic_02,59.5,2
ischemic_02,58.9,2
ischemic_02,59.8,2
ischemic_02,30.1,2
ischemic_02,29.7,2
ischemic_02,30.4,2
ischemic_02,59.2,2
ischemic_02,60.1,2
ischemic_02,59.4,2
ischemic_03,52.1,2
ischemic_03,53.4,2
ischemic_03,52.8,2
ischemic_03,53.2,2
ischemic_03,52.9,2
ischemic_03,15.5,2
ischemic_03,15.1,2
ischemic_03,15.8,2
ischemic_03,53.0,2
ischemic_03,53.5,2
ischemic_04,65.4,2
ischemic_04,66.0,2
ischemic_04,65.8,2
ischemic_04,66.2,2
ischemic_04,20.1,2
ischemic_04,19.8,2
ischemic_04,20.3,2
ischemic_04,65.7,2
ischemic_04,66.1,2
ischemic_04,65.9,2
ischemic_05,55.0,2
ischemic_05,55.5,2
ischemic_05,54.8,2
ischemic_05,22.1,2
ischemic_05,21.9,2
ischemic_05,22.4,2
ischemic_05,22.0,2
ischemic_05,55.2,2
ischemic_05,55.8,2
ischemic_05,55.3,2
normal_06,51.0,0
normal_06,51.5,0
normal_06,50.8,0
normal_06,51.2,0
normal_06,51.7,0
normal_06,50.9,0
normal_06,51.3,0
normal_06,51.9,0
normal_06,51.1,0
normal_06,51.6,0
hemorrhagic_06,70.1,1
hemorrhagic_06,12.3,1
hemorrhagic_06,95.4,1
hemorrhagic_06,30.8,1
hemorrhagic_06,80.2,1
hemorrhagic_06,15.9,1
hemorrhagic_06,90.5,1
hemorrhagic_06,25.6,1
hemorrhagic_06,85.7,1
hemorrhagic_06,48.2,1
ischemic_06,50.1,2
ischemic_06,50.8,2
ischemic_06,51.2,2
ischemic_06,18.4,2
ischemic_06,18.9,2
ischemic_06,18.2,2
ischemic_06,50.5,2
ischemic_06,51.0,2
ischemic_06,51.5,2
ischemic_06,50.3,2
"""

def create_master_dataset():
    """
    Creates the 'data' directory and writes the master training dataset.
    This is the definitive method to create the required training file.
    """
    print("--- Running Dataset Generator ---")

    try:
        data_dir = 'data'
        file_path = os.path.join(data_dir, 'master_signal_data.csv')

        # Create the 'data' directory if it doesn't exist
        if not os.path.exists(data_dir):
            print(f"Directory '{data_dir}' not found. Creating it...")
            os.makedirs(data_dir)
            print(f"[SUCCESS] Directory '{data_dir}' created.")
        else:
            print(f"Directory '{data_dir}' already exists.")

        # Write the data to the CSV file, overwriting if it exists
        with open(file_path, 'w', newline='') as f:
            f.write(csv_data.strip())
            
        # Verify the file was created and is not empty
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            print(f"[SUCCESS] Data has been correctly written to '{file_path}'.")
            print("You are now ready to run 'train_model.py'.")
        else:
            raise IOError("File was not written correctly or is empty.")

    except Exception as e:
        print(f"[FATAL ERROR] An error occurred: {e}")
        print("Please check your file permissions and try again.")
    
    print("--- Dataset Generator Finished ---")

if __name__ == "__main__":
    create_master_dataset()

