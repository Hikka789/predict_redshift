import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt


df = pd.read_csv('sdss_quasars.csv', sep=',', skiprows=1, header=None, 
                 names=['g', 'z', 'run', 'rerun', 'camcol', 'field', 'objID'])


df = df.apply(pd.to_numeric, errors='coerce').dropna()


print("Первые 5 строк после очистки:")
print(df.head())
print("\nИнформация о типах данных:")
print(df.dtypes)


features = df[['g', 'run', 'rerun', 'camcol', 'field']]
target = df['z']


X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)


model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print(f"\nMSE: {mean_squared_error(y_test, y_pred):.3f}")
print(f"R2: {r2_score(y_test, y_pred):.3f}")


plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], 
         [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Истинное z')
plt.ylabel('Предсказанное z')
plt.title('Качество предсказания красного смещения')
plt.show()


plt.bar(features.columns, model.feature_importances_)
plt.title('Важность признаков')
plt.xticks(rotation=45)
plt.show()