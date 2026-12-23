# Yellow River Basin — CARE-Net-Lite implementation

## Kaggle
Extract this folder. Import `Yellow_River_Complete_Kaggle.ipynb` into Kaggle, attach the original Excel workbook as a private dataset, select CPU and run all. The notebook verifies the workbook SHA-256 and runs the full pipeline. Results are written to `/kaggle/working/Yellow_River_Complete_Results.zip`.

## Source files
The six Python scripts are the same source embedded in the notebook. `protocol_lock.json` preserves the locked evaluation settings. `reference_results/` contains the original aggregate supporting tables and numerical audit for comparison. `requirements.txt` records the reported core package versions; Kaggle may have different versions.

## Data access
The original workbook and observation-level data are not included. Obtain authorization before public redistribution.

## Verification
Python source syntax was checked; the complete training pipeline was not rerun when packaging this folder.
