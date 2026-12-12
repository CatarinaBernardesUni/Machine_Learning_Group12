# Machine_Learning_Group12

90-day repeat-purchase prediction (Machine Learning 2026/2027, Group 12).

## Repository structure

```
Machine_Learning_Group12/
├── data/                                                   # Raw datasets: train, test, clients and Kaggle sample submission
├── Homework/                                               # Homework notebooks and its assignment PDF
├── Final_Project/ # Final project
│   ├── notebooks/
│   │   ├── 01_exploration.ipynb                            # EDA
│   │   ├── 02_preprocessing_benchmarks.ipynb               # Preprocessing + baseline benchmarks
│   │   ├── 03_feature_selection.ipynb                      # Feature selection
│   │   ├── 04_models_and_tuning.ipynb                      # Model comparison and hyperparameter tuning
│   │   ├── 05_open_ended_section.ipynb                     # Open-ended section
│   │   ├── 06_final_evaluation_and_deployment.ipynb        # Final evaluation and test predictions
│   │   ├── project_setup.py                                # Shared helpers: paths, preprocessing pipeline, scoring
│   │   ├── selection_setup.py                              # Feature-selection strategy used inside the pipeline
│   │   └── tuning_setup.py                                 # Fold scoring helpers for tuning (notebook 04)
│   ├── logs/                                               # JSON logs of preprocessing, selection and model results
│   └── *.pdf                                               # Project assignment
├── submissions/                                            # Copies of the CSVs submitted to Kaggle (see purpose.md)
├── moodle_submissions/                                     # Files delivered on Moodle (handout + zipped notebook)
└── environment.yml                                         # Conda environment
```