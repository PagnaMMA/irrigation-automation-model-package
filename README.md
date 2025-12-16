# Irrigation Automation Model

A machine learning model package to perform n irrigation automation according to some conditions.

## Installation

Install directly from GitHub:
```bash
pip install git+https://github.com/PagnaMMA/irrigation-automation-model-package.git
```

## Usage
```python
from irrigation_model import IrrigationPredictor

# Initialize the predictor
predictor = IrrigationPredictor()

# Make predictions
# Example feature
features = [25.5, 110.0, 6.5, 0.65, 60.0, 70.0, 65.0, 1.5, 'Alkaline Soil', 'maize']  

prediction = predictor.predict_irrigation(features)
print(f"Predicted irrigation: {prediction}")
```

## Model Details

- Model type: [LIGHTGBOOST]
- Features: [Temperature, Rainfall, PH, Moisture, Nitrogen, Potassium, Phosphorous, Carbon, Soil_Type, Crop_Type]

- Target: Power On/Off Irrigation System (0/1)

## Version History

- 0.1.0: Initial release
- 0.1.1: Fix requirements files and predictor class to install the package LGBM
- 0.1.2: 
* Fix: Handle legacy label encoder format and add libgomp dependency
* Updated predictor to support both new and legacy label encoder formats
* Fixed KeyError by checking for 'le_soil'/'le_crop' keys and converting to new format
```