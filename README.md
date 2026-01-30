# Campus Placement Prediction

A data science project to predict student placement outcomes based on academic scores, skills, and internship details.

## Project Structure
- `generate_data.py`: Generates a mock dataset `placement_data.csv`.
- `train_model.py`: Performs EDA, trains Logistic Regression and Random Forest models, and saves visualization plots.
- `requirements.txt`: List of dependencies.
- `placement_data.csv`: Generated mock dataset (created after running `generate_data.py`).

## Features Evaluated
- **CGPA**: Academic performance (0-10 scale).
- **Internships**: Number of internships completed.
- **Projects**: Number of academic projects.
- **Skills_Score**: Quantified skill level (0-100).

## Setup & Usage

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Data:**
   ```bash
   python generate_data.py
   ```
   This creates `placement_data.csv`.

3. **Train Model & Analyze:**
   ```bash
   python train_model.py
   ```
   This will output:
   - Model accuracy and classification report.
   - `pairplot.png`: Feature relationships.
   - `correlation_matrix.png`: Heatmap of variable correlations.
   - `feature_importance.png`: Bar chart of top influencing factors.

## Results
- The project compares Logistic Regression and Random Forest classifiers.
- Random Forest generally provides better accuracy for this synthetic dataset due to non-linear relationships.
