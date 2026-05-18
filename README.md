# Automated Vehicle Telemetry Analytics for High-Speed Steering Stability Assessment Using Object-Oriented Python Pipelines

## Overview

This project presents an automated Object-Oriented Python telemetry analytics pipeline designed to evaluate steering stability characteristics during high-speed vehicle operation.

The system processes raw vehicle telemetry data, performs automated cleaning and preprocessing, computes statistical analytics using NumPy, and generates both static and animated engineering visualizations using Plotly.

The project was developed under:

- **Pillar 7: Autonomous Systems & Robotics**
- **AUT-04: Steering Angle vs. Velocity**
- **Technological University of the Philippines – Manila**

Author:
**Jitse Jewel M. Thio-ac**

---

# Project Objectives

The telemetry analytics pipeline was developed to:

- Automate telemetry preprocessing and filtering
- Isolate high-speed driving conditions (`speed_kmph > 80`)
- Evaluate steering-angle variability
- Analyze steering stability during elevated vehicle speeds
- Generate engineering visualizations for interpretation
- Simulate telemetry progression using animated graphics

---

# Dataset

Dataset Source:

https://www.kaggle.com/datasets/sonalshinde123/vehicle-telemetry-for-driver-behavior-analysis

Download the dataset and place the CSV file inside the `data/` folder.

Expected filename:

```text
dataset_original.csv