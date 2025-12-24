# F1 Tyre Life Prediction

A machine learning project to predict F1 tyre life based on historical race data.

## Project Structure

```
├── data/
│   ├── raw/
│   │   └── ml_summary_all_years.csv  <-- Place your dataset here
│   └── processed/                    <-- For cleaned data and saved models
│
├── notebooks/
│   └── 01_EDA_and_Modeling.ipynb     <-- For interactive exploration
│
├── src/
│   ├── __init__.py                   <-- Makes 'src' a Python package
│   ├── data_handler.py               <-- For loading and cleaning data
│   ├── model_trainer.py              <-- For training and evaluating models
│   └── visuals.py                    <-- For creating plots
│
├── main.py                           <-- The main script to run everything
├── app.py                            <-- Streamlit web interface
├── requirements.txt                  <-- Lists all project dependencies
└── README.md                         <-- Project documentation
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place your data:**
   - Download your F1 dataset and place it in `data/raw/ml_summary_all_years.csv`

3. **Run the pipeline:**
   ```bash
   python main.py
   ```

## Usage

### Quick Start

1. **Train the model first** (if not already trained):
   ```bash
   python main.py
   ```

2. **Launch the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
   
   The app will open in your default web browser where you can:
   - Input weather conditions and track parameters
   - Select tyre compound
   - Get real-time predictions on tyre life
   - View pit stop recommendations

### Interactive Exploration
Open the Jupyter notebook for interactive data exploration:
```bash
jupyter notebook notebooks/01_EDA_and_Modeling.ipynb
```

### Individual Components

#### Data Handling
```python
from src.data_handler import DataHandler

# Load and clean data
handler = DataHandler("data/raw/ml_summary_all_years.csv")
raw_data = handler.load_data()
clean_data = handler.clean_data()
```

#### Model Training
```python
from src.model_trainer import ModelTrainer

# Train models
trainer = ModelTrainer()
trainer.prepare_data(clean_data, target_column="tyre_life")
trainer.train_models()
results = trainer.evaluate_models()
```

#### Visualization
```python
from src.visuals import Visualizer

# Create plots
viz = Visualizer()
viz.plot_data_distribution(clean_data)
viz.plot_correlation_matrix(clean_data)
```

## Features

- **Data Processing**: Automated data loading and cleaning
- **Multiple Models**: Linear Regression, Random Forest, XGBoost, and LightGBM implementations
- **Interactive Web Interface**: Beautiful Streamlit frontend for real-time predictions
- **Visualization**: Comprehensive plotting for data exploration and model evaluation
- **Model Persistence**: Save and load trained models
- **Modular Design**: Easy to extend and modify

## Model Performance

The pipeline includes evaluation metrics:
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.

