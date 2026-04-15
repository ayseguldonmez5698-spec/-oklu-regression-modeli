import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
diabetes = load_diabetes()


X_raw = diabetes.data[:, [0, 2, 4, 1]]
y = diabetes.target



scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

model = LinearRegression()
model.fit(X_scaled, y)
 
yeni_hasta_verisi = np.array([[55, 29.5, 210, 1 ]])
yeni_hasta_scaled = scaler.transform(yeni_hasta_verisi)
tahmin_sonucu = model.predict(yeni_hasta_scaled)
# 5. SONUÇLARI YAZDIRMA
print("--- MODEL ANALİZİ ---")
print(f"Katsayılar (Ağırlıklar): {model.coef_}")
print(f"Kesişim Noktası (Sabit): {model.intercept_:.2f}")
print(f"Model Başarı Skoru (R2): {r2_score(y, model.predict(X_scaled)):.2f}")

print("\n--- ÖRNEK HASTA TAHMİNİ ---")
print(f"Yaş: 55, BMI: 29.5, Kolesterol: 210")
print(f"Tahmin Edilen Tansiyon Endeksi: {tahmin_sonucu[0]:.2f}")

# 6. GÖRSELLEŞTİRME
plt.figure(figsize=(10, 6))
y_pred = model.predict(X_scaled)

plt.scatter(y, y_pred, color='teal', alpha=0.5, label='Veri Noktaları')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Mükemmel Tahmin Çizgisi')
plt.xlabel('Gerçek Tansiyon Değerleri')
plt.ylabel('Modelin Tahminleri')
plt.title('Yaş, BMI ve Kolesterol ile Tansiyon Tahmini')
plt.legend()
plt.grid(True)
plt.show()

# Sadece Yaş ve BMI'yı alarak 3D çizim yapalım
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# X: Yaş, Y: BMI, Z: Tansiyon (Gerçek Veriler)
ax.scatter(X_raw[:, 0], X_raw[:, 1], y, c='teal', alpha=0.5)

ax.set_xlabel('Yaş')
ax.set_ylabel('BMI (Kilo)')
ax.set_zlabel('Tansiyon Endeksi')
plt.title('Yaş ve Kilo/BMI\'nın Tansiyona Etkisi (3D)')
plt.show()