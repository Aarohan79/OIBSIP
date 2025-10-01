import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
import os
import matplotlib.pyplot as plt  


df = pd.read_csv('Iris.csv') 

# Display the first few rows
print("--- Head of the Dataset ---")
print(df.head())
print("\n")

# Display information 
print("--- Dataset Info ---")
df.info()
print("\n")

# Display count 
print("--- Species Value Counts ---")
print(df['Species'].value_counts())
print("\n")

#graph
plt.figure(figsize=(6,4))
df['Species'].value_counts().plot(kind='bar', color=['skyblue', 'lightgreen', 'salmon'])
plt.title('Species Distribution')
plt.xlabel('Species')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Delete Id column 
if 'Id' in df.columns:
    df = df.drop('Id', axis=1)

#for missing values
X = df.drop('Species', axis=1)
X = X.select_dtypes(include=['float64', 'int64'])  # Keep only numeric columns
if X.isnull().any().any():
    X = X.fillna(X.mean())  # Fill missing values with column mean

# Separate features (X) and target (y)
y = df['Species']

# Spliting data (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

#  KNN  with k=7
knn = KNeighborsClassifier(n_neighbors=7)

# training data
knn.fit(X_train, y_train)

#  predictions on test set
y_pred = knn.predict(X_test)


# classification report 
print("--- Classification Report ---")
print(classification_report(y_test, y_pred))