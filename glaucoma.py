# %%
import pandas as pd
import re
from sklearn.preprocessing import LabelEncoder

# --- 1. Load Data and Imputation ---
df = pd.read_csv("glaucoma.csv")
# Impute NaNs in multi-entry columns with a meaningful 'None' category
df['Medical History'].fillna('No History', inplace=True)
df['Medication Usage'].fillna('No Meds', inplace=True)
df['Visual Symptoms'].fillna('No Symptoms', inplace=True) 


# --- 2. Numerical Feature Extraction (from packed strings) ---

def extract_float(text, keyword):
    """Safely extracts a float value associated with a keyword using regex."""
    # Pattern to find the keyword followed by a colon and the float number
    match = re.search(rf'{re.escape(keyword)}: (\d+\.?\d*)', str(text))
    return float(match.group(1)) if match else 0.0 # Use 0.0 as placeholder for missing values

# Apply the extraction to create new numerical columns
df = df.assign(
    Sensitivity=df['Visual Field Test Results'].apply(lambda x: extract_float(x, 'Sensitivity')),
    Specificity=df['Visual Field Test Results'].apply(lambda x: extract_float(x, 'Specificity')),
    RNFL_Thickness=df['Optical Coherence Tomography (OCT) Results'].apply(lambda x: extract_float(x, 'RNFL Thickness')),
    GCC_Thickness=df['Optical Coherence Tomography (OCT) Results'].apply(lambda x: extract_float(x, 'GCC Thickness')),
    Retinal_Volume=df['Optical Coherence Tomography (OCT) Results'].apply(lambda x: extract_float(x, 'Retinal Volume')),
    Macular_Thickness=df['Optical Coherence Tomography (OCT) Results'].apply(lambda x: extract_float(x, 'Macular Thickness'))
)

# --- 3. One-Hot Encoding for Multi-Entry Columns ---

multi_entry_cols = ['Visual Symptoms', 'Medical History', 'Medication Usage']
for col in multi_entry_cols:
    # Split the string by comma, explode to separate rows, and get dummies
    dummies = df[col].str.split(',').explode().str.strip()
    # Aggregate back to the original index using max (OR logic: 1 if patient has it, 0 otherwise)
    dummies = pd.get_dummies(dummies, prefix=col).groupby(level=0).max()
    df = pd.concat([df, dummies], axis=1)

# --- 4. One-Hot Encoding for Simple Categorical Columns ---

simple_cat_cols = ['Gender', 'Visual Acuity Measurements', 'Family History', 'Cataract Status', 'Angle Closure Status', 'Glaucoma Type']
df = pd.get_dummies(df, columns=simple_cat_cols, drop_first=True)


# --- 5. Final Cleanup and Target Definition ---

# Encode the target variable
le = LabelEncoder()
df['Diagnosis_Encoded'] = le.fit_transform(df['Diagnosis']) # Glaucoma=0, No Glaucoma=1 (for this specific fit)

# Drop original columns that are now redundant or identifiers
cols_to_drop = [
    'Patient ID', 'Visual Field Test Results', 'Optical Coherence Tomography (OCT) Results',
    'Visual Symptoms', 'Medical History', 'Medication Usage', 'Diagnosis'
]

X = df.drop(columns=cols_to_drop + ['Diagnosis_Encoded'])
y = df['Diagnosis_Encoded']

print(f"Feature Engineering Complete. Final Feature Count: {X.shape[1]}")
print("\nFirst 5 rows of the prepared feature matrix (X):")
print(X.head().to_markdown(index=False))


