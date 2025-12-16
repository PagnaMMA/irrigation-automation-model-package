import os
import pandas as pd
import numpy as np
import joblib

class IrrigationPredictor:
    """
    A class to load,make predictions with the trained irrigation model.
    And finally display the results
    """
    
    def __init__(self):
        """Initialize the predictor by loading the trained model."""
        # Get the directory where the files are located
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Loadind of the model file(s)
        model_path = os.path.join(current_dir, 'LightGBM_irrigation_model.pkl')
        label_encoder_path = os.path.join(current_dir, 'label_encoders.pkl')

        try:
            model_path
            self.model = self._load_pickle_file(model_path)
        except FileNotFoundError:
            self.model = None
        
        try:
            encoders_data = self._load_pickle_file(label_encoder_path)
            # Handle different pickle file structures
            if 'label_encoders' in encoders_data:
                self.label_encoder = encoders_data['label_encoders']
            elif 'le_soil' in encoders_data and 'le_crop' in encoders_data:
                # Convert from old format to new format
                self.label_encoder = {
                    'Soil': encoders_data['le_soil'],
                    'Crop': encoders_data['le_crop']
                }
            else:
                raise ValueError(f"Unknown label encoder format. Keys found: {list(encoders_data.keys())}")
        except FileNotFoundError:
            self.label_encoder = None

    def _load_pickle_file(self, file_path):
        """
        Load a pickle file using joblib (handles both compressed and uncompressed).

        Parameters:
        -----------
        filepath : str
            Path to the pickle file

        Returns:
        --------
        object
            The unpickled object
        """
        return joblib.load(file_path)
    
    def predict_irrigation(self, input_data):
        """
        Predict irrigation need based on input parameters.
        
        Parameters:
        -----------
        temperature : float - Temperature in Celsius
        moisture : float - Soil moisture level (0-1)
        rainfall : float - Rainfall in mm
        ph : float - Soil pH level
        nitrogen : float - Nitrogen content
        phosphorous : float - Phosphorous content
        potassium : float - Potassium content
        carbon : float - Carbon content
        soil_type : str - Type of soil (e.g., 'Loamy Soil', 'Sandy Soil', etc.)
        crop_type : str - Type of crop (e.g., 'rice', 'wheat', etc.)
        
        Returns:
        --------
        prediction : int - 0 (No irrigation needed) or 1 (Irrigation needed)
        probability : float - Probability of needing irrigation
        recommendation : str - Human-readable recommendation
        """
        # Create input dataframe
        input = pd.DataFrame([{
        'Temperature': input_data[0],
        'Rainfall': input_data[1],
        'PH': input_data[2],
        'Moisture': input_data[3],
        'Nitrogen': input_data[4],
        'Potassium': input_data[5],
        'Phosphorous': input_data[6],
        'Carbon': input_data[7],
        'Soil': input_data[8],
        'Crop': input_data[9],
        }])

        # Encode categorical features
        try:
            input['Soil_Encoded'] = self.label_encoder['Soil'].transform(input['Soil'])
        except ValueError:
            raise ValueError(f"Unknown soil type: '{input['Soil']}'. Available: {list(self.label_encoder['Soil'].classes_)}")

        try:
            input['Crop_Encoded'] = self.label_encoder['Crop'].transform(input['Crop'])
        except ValueError:
            raise ValueError(f"Unknown crop type: '{input['Crop']}'. Available: {list(self.label_encoder['Crop'].classes_)}")

        features = ['Temperature', 'Rainfall', 'PH', 'Moisture', 'Nitrogen', 'Potassium',
                'Phosphorous', 'Carbon', 'Soil_Encoded', 'Crop_Encoded']

        X_input = input[features]
        
        # Get prediction and probabilities
        prediction = self.model.predict(X_input)[0]
        probability = self.model.predict_proba(X_input)[0][1]

        # Generate recommendation
        if prediction == 1:
            recommendation = f" IRRIGATION NEEDED (Confidence: {probability*100:.1f}%)"
        else:
            recommendation = f" NO IRRIGATION NEEDED (Confidence: {(1-probability)*100:.1f}%)"

        return prediction, probability, recommendation

    def display_result(self, input_data):
        """
        Display the input data and prediction results.
        Parameters:
        -----------
        input_data : list
        Parameters:
        -----------
        temperature : float - Temperature in Celsius
        moisture : float - Soil moisture level (0-1)
        rainfall : float - Rainfall in mm
        ph : float - Soil pH level
        nitrogen : float - Nitrogen content
        phosphorous : float - Phosphorous content
        potassium : float - Potassium content
        carbon : float - Carbon content
        soil_type : str - Type of soil (e.g., 'Loamy Soil', 'Sandy Soil', etc.)
        crop_type : str - Type of crop (e.g., 'rice', 'wheat', etc.)
        ------------
        Returns:
        -----------
        predicted_irrigation_state : str
            Predicted irrigation state (0 or 1).
        predicted_probabilities : dict, optional
            Probability scores for each irrigation state.
        recommendation : str
            Human-readable recommendation based on the prediction.
            """
        
        print("\n" + "="*70)
        print("Predictions Results")
        print("="*70)
        temperature = input_data[0]
        rainfall = input_data[1]
        ph = input_data[2]
        moisture = input_data[3]
        nitrogen = input_data[4]
        potassium = input_data[5]
        phosphorous = input_data[6]
        carbon = input_data[7]
        soil = input_data[8]
        crop = input_data[9]
        print(f"\n ==> Input Data:")
        print(f" - Temperature: {temperature} °C")
        print(f" - Rainfall: {rainfall} mm")
        print(f" - PH: {ph}")
        print(f" - Moisture: {moisture} %")
        print(f" - Nitrogen: {nitrogen} kg/ha")
        print(f" - Potassium: {potassium} kg/ha")
        print(f" - Phosphorous: {phosphorous} kg/ha")
        print(f" - Carbon: {carbon} %")
        print(f" - Soil Type: {soil}")
        print(f" - Crop Type: {crop}")
        print("\n" + "="*70)
        print(f"\n ==> Predictions:")
        try:
            predicted, probability, recommendation = self.predict_irrigation(input_data)
            print(f"\n Predicted Irrigation State: {predicted}")
            print(f"\n Recommendation: {recommendation}")
            bar = "█" * int(probability * 50)
            print(f"\n Confidence:{bar} ==> {probability*100:.2f}%")
        except ValueError as e:
            print(f"Error in prediction: {e}")

