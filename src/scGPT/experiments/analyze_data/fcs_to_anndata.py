import os
import logging
from pathlib import Path
from readfcs import read  # using the readfcs package's read function

logging.basicConfig(level=logging.INFO)

class BatchFCSConverter:
    def __init__(self, input_dir: str, output_dir: str):
        """
        Initialize the batch converter with input and output directories.
        Creates the output directory if it does not exist.
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def convert_all(self):
        """
        Find all .fcs files in the input directory and convert each to .h5ad in the output directory.
        """
        # List all .fcs files in the input directory
        fcs_files = sorted(self.input_dir.glob("*.fcs"))
        if not fcs_files:
            logging.info(f"No .fcs files found in {self.input_dir}")
            return

        for fcs_path in fcs_files:
            file_name = fcs_path.name
            try:
                logging.info(f"Converting '{file_name}'...")
                # Use readfcs to get an AnnData object (utilizes the updated ReadFCS internally)
                adata = read(str(fcs_path), ignore_offset_error=True)  # ensure path is str if Path not directly supported
                # Define output file path with .h5ad extension
                output_path = self.output_dir / f"{fcs_path.stem}.h5ad"
                # Save AnnData to .h5ad file
                adata.write_h5ad(output_path)
                logging.info(f"Successfully saved '{output_path.name}'")
            except Exception as e:
                logging.error(f"Failed to convert '{file_name}': {e}")

if __name__ == "__main__":
    input_directory = "/mnt/scratch/gn2301/cyto_fm/cytof/prince/fcs"
    output_directory = "/mnt/scratch/gn2301/FlowRepo/anndata/PRINCE"
    
    converter = BatchFCSConverter(input_directory, output_directory)
    converter.convert_all()