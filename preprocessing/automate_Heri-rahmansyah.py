import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(file_path):
    """Memuat data dari path tertentu."""
    return pd.read_csv(file_path)

def preprocess_data(df):
    """Melakukan preprocessing pada data HR Attrition."""
    # 1. Menghapus kolom konstan/ID
    cols_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    df_cleaned = df.drop(columns=cols_to_drop, errors='ignore')

    # 2. Memisahkan fitur dan target
    X = df_cleaned.drop(columns=['Attrition'])
    y = df_cleaned['Attrition']

    # 3. Label Encoding pada target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # 4. Memisahkan tipe kolom
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # 5. One-Hot Encoding
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)

    # 6. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # 7. StandardScaler
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])

    # 8. Gabungkan kembali dengan target
    train_df = X_train_scaled.copy()
    train_df['Attrition'] = y_train

    test_df = X_test_scaled.copy()
    test_df['Attrition'] = y_test

    return train_df, test_df

def main():
    print("Memulai proses otomatisasi preprocessing...")

    # Path relative
    raw_data_path = 'hr_attrition_raw/WA_Fn-UseC_-HR-Employee-Attrition.csv'
    output_dir = 'hr_attrition_preprocessing'

    try:
        # Load data
        print("Memuat dataset mentah...")
        df = load_data(raw_data_path)

        # Preprocessing
        print("Melakukan preprocessing data...")
        train_df, test_df = preprocess_data(df)

        # Simpan
        print(f"Membuat direktori output di '{output_dir}' (jika belum ada)...")
        os.makedirs(output_dir, exist_ok=True)

        train_df.to_csv(os.path.join(output_dir, 'train_df.csv'), index=False)
        test_df.to_csv(os.path.join(output_dir, 'test_df.csv'), index=False)

        print("Preprocessing berhasil! Data train dan test telah disimpan.")
    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

if __name__ == "__main__":
    main()
