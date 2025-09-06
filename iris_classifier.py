import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

def load_data():
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    return df

def explore_data(df):
    # Pairplot
    sns.pairplot(df, hue="target", palette="Set2", diag_kind="hist")
    plt.show()
    # Correlation heatmap
    plt.figure(figsize=(6, 4))
    sns.heatmap(df.drop(columns="target").corr(), annot=True, cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.show()

def train_random_forest(X_train, y_train, X_test, y_test):
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X_train, y_train)
    acc = rf.score(X_test, y_test)
    print(f"Random Forest Accuracy: {acc:.3f}")
    return rf

def train_knn(X_train, y_train, X_test, y_test, n_neighbors=5):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train_scaled, y_train)
    acc = knn.score(X_test_scaled, y_test)
    print(f"KNN Accuracy (k={n_neighbors}): {acc:.3f}")
    return knn

def add_features(df):
    df = df.copy()
    df["petal_area"] = df["petal length (cm)"] * df["petal width (cm)"]
    df["sepal_area"] = df["sepal length (cm)"] * df["sepal width (cm)"]
    return df

def main():
    df = load_data()
    X = df.drop(columns="target")
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Exploring data...")
    explore_data(df)
    
    print("Training Random Forest...")
    train_random_forest(X_train, y_train, X_test, y_test)
    
    print("Training KNN...")
    train_knn(X_train, y_train, X_test, y_test)
    
    print("Adding engineered features...")
    df_eng = add_features(df)
    X_eng = df_eng.drop(columns="target")
    y_eng = df_eng["target"]
    X_train_eng, X_test_eng, y_train_eng, y_test_eng = train_test_split(X_eng, y_eng, test_size=0.2, random_state=42)
    
    print("Random Forest with engineered features...")
    train_random_forest(X_train_eng, y_train_eng, X_test_eng, y_test_eng)
    print("KNN with engineered features...")
    train_knn(X_train_eng, y_train_eng, X_test_eng, y_test_eng)

if __name__ == "__main__":
    main()
