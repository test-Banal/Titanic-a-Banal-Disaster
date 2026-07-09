# TEST PREMIERE COMPETITION KAGGLE
# Apprentissage et test outil, site, et fonctionnement projet  

# ============================================================
# TITANIC KAGGLE - VERSION SIMPLE ET PROPRE
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ============================================================
# 1. CHARGER LES DONNÉES
# ============================================================

train = pd.read_csv("/kaggle/input/competitions/titanic/train.csv")
test = pd.read_csv("/kaggle/input/competitions/titanic/test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

display(train.head())

# ============================================================
# 2. COPIER LES DONNÉES POUR ÉVITER DE MODIFIER LES ORIGINAUX
# ============================================================

train_data = train.copy()
test_data = test.copy()


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

# Taille de la famille à bord
train_data["FamilySize"] = train_data["SibSp"] + train_data["Parch"] + 1
test_data["FamilySize"] = test_data["SibSp"] + test_data["Parch"] + 1

# Est-ce que la personne voyage seule ?
train_data["IsAlone"] = (train_data["FamilySize"] == 1).astype(int)
test_data["IsAlone"] = (test_data["FamilySize"] == 1).astype(int)

# Extraire le titre depuis le nom : Mr, Mrs, Miss, Master...
train_data["Title"] = train_data["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
test_data["Title"] = test_data["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

# Regrouper les titres rares
rare_titles = [
    "Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major",
    "Rev", "Sir", "Jonkheer", "Dona"
]

train_data["Title"] = train_data["Title"].replace(rare_titles, "Rare")
test_data["Title"] = test_data["Title"].replace(rare_titles, "Rare")

train_data["Title"] = train_data["Title"].replace({
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs"
})

test_data["Title"] = test_data["Title"].replace({
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs"
})


# ============================================================
# 4. GÉRER LES VALEURS MANQUANTES
# ============================================================

# Age : on remplace par la médiane
train_data["Age"] = train_data["Age"].fillna(train_data["Age"].median())
test_data["Age"] = test_data["Age"].fillna(test_data["Age"].median())

# Fare : il manque parfois une valeur dans test
train_data["Fare"] = train_data["Fare"].fillna(train_data["Fare"].median())
test_data["Fare"] = test_data["Fare"].fillna(test_data["Fare"].median())

# Embarked : on remplace par la valeur la plus fréquente
train_data["Embarked"] = train_data["Embarked"].fillna(train_data["Embarked"].mode()[0])
test_data["Embarked"] = test_data["Embarked"].fillna(test_data["Embarked"].mode()[0])


# ============================================================
# 5. CHOISIR LES FEATURES
# ============================================================

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked",
    "FamilySize",
    "IsAlone",
    "Title"
]

X = train_data[features]
y = train_data["Survived"]
X_test = test_data[features]



# ============================================================
# 6. ENCODER LES VARIABLES TEXTE
# ============================================================

X = pd.get_dummies(X, columns=["Sex", "Embarked", "Title"])
X_test = pd.get_dummies(X_test, columns=["Sex", "Embarked", "Title"])

# Aligner les colonnes train/test au cas où une catégorie manque dans test
X, X_test = X.align(X_test, join="left", axis=1, fill_value=0)

print("X shape:", X.shape)
print("X_test shape:", X_test.shape)


# ============================================================
# 7. TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
# 8. MODÈLE RANDOM FOREST
# ============================================================
# Utilisation de Random Forest car : 
# - donnees petites < 800
# - donnees tabulaires (pas d'images ni de textes)
# - relation non lineaires 
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

valid_predictions = model.predict(X_valid)
accuracy = accuracy_score(y_valid, valid_predictions)

print("Validation accuracy:", accuracy)


# ============================================================
# 9. ENTRAÎNER LE MODÈLE FINAL SUR TOUT LE TRAIN
# ============================================================

final_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42
)

final_model.fit(X, y)


# ============================================================
# 10. PRÉDIRE SUR LE TEST SET
# ============================================================

final_predictions = final_model.predict(X_test)


# ============================================================
# 11. CRÉER LE FICHIER DE SOUMISSION
# ============================================================

submission = pd.DataFrame({
    "PassengerId": test_data["PassengerId"],
    "Survived": final_predictions
})

submission.to_csv("submission.csv", index=False)

display(submission.head())

print("submission.csv créé avec succès !")
