import pandas as pd
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

# Replace this to your own relative PC path.
folder_path = r"C:\Users\fahad\Downloads\archive"

csv_files = glob.glob(os.path.join(folder_path,"*.csv"))

df_list = [pd.read_csv(file) for file in csv_files]

df = pd.concat(df_list, ignore_index=True)

df = df.dropna(subset=["FORCE_2020_LITHOFACIES_LITHOLOGY"])

y = df["FORCE_2020_LITHOFACIES_LITHOLOGY"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)  

X = df.drop(["WELL", "DEPTH_MD", "X_LOC", "Y_LOC", "Z_LOC", "GROUP", "FORMATION", "FORCE_2020_LITHOFACIES_LITHOLOGY", "FORCE_2020_LITHOFACIES_CONFIDENCE"], axis=1)

X = X.select_dtypes(include=['number'])

X = X.fillna(X.mean())

X = X.fillna(-1)  # as a last resort


print(df["FORCE_2020_LITHOFACIES_LITHOLOGY"])

na_amount = df["FORCE_2020_LITHOFACIES_LITHOLOGY"].isna().sum()
total_rows = len(df["FORCE_2020_LITHOFACIES_LITHOLOGY"])
print("na amount:", na_amount)
print("total amount:", total_rows)




scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# smote = SMOTE(random_state=42) 

# # X_train, y_train  = smote.fit_resample(X_train, y_train)


__all__ = ["X_train", "X_test", "y_train", "y_test", "encoder"]


print(pd.Series(y_encoded).value_counts())

counts = df['FORCE_2020_LITHOFACIES_LITHOLOGY'].value_counts