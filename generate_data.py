import pandas as pd
import numpy as np
import random

def generate_placement_data(num_samples=500):
    np.random.seed(42)
    random.seed(42)

    # Features
    cgpa = np.round(np.random.uniform(6.0, 10.0, num_samples), 2)
    internships = np.random.randint(0, 4, num_samples)
    projects = np.random.randint(1, 5, num_samples)
    
    # Skills score (0-100) based loosely on CGPA + random noise
    skills_score = np.round(cgpa * 8 + np.random.normal(10, 5, num_samples) + internships * 5, 0)
    skills_score = np.clip(skills_score, 40, 100)

    # Placement Status Logic (Weighted probability)
    # Higher CGPA, more internships, more skills -> Higher chance
    placement_prob = (
        (cgpa / 10) * 0.4 + 
        (internships / 3) * 0.2 + 
        (skills_score / 100) * 0.4
    )
    
    # Add some noise to probability
    placement_prob += np.random.normal(0, 0.05, num_samples)
    placement_prob = np.clip(placement_prob, 0, 1)

    placed = [1 if p > 0.6 else 0 for p in placement_prob]

    data = pd.DataFrame({
        'CGPA': cgpa,
        'Internships': internships,
        'Projects': projects,
        'Skills_Score': skills_score,
        'Placed': placed
    })

    return data

if __name__ == "__main__":
    df = generate_placement_data(1000)
    df.to_csv("placement_data.csv", index=False)
    print("placement_data.csv generated successfully with 1000 records.")
