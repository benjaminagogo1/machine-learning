import numpy as np

class NearestCentroid:
      def fit(self, X, y):
            self.classes = np.unique(y)
            self.centroids = np.array([
                  X[y==c].mean(axis=0) for c in self.classes
            ])
      def predict(self, X):
            distances = np.array([
                  np.sqrt(((X- c) ** 2).sum(axis=1))
                  for c in self.centroids
            ])
            return self.classes[distances.argmin(axis=0)]
      


X_train = np.array([
    [36.5, 75],
    [37.0, 80],
    [36.8, 78],
    [38.5, 98],
    [39.0, 100],
    [38.7, 95]
])

y_train = np.array([
    "Healthy",
    "Healthy",
    "Healthy",
    "Sick",
    "Sick",
    "Sick"
])



model = NearestCentroid()

model.fit(X_train, y_train)

X_new = np.array([
      [37.0, 82]
])

prediction = model.predict(X_new)

print(prediction)



rng = np.random.RandomState(42)
print(rng.randn(5))