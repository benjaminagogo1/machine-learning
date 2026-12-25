class LinearRegressionNormal:
      def __init__(self):
            self.w = 0.0
            self.b = 0.0

      def fit(self, X, y):
            n = len(X)
            x_mean = sum(X) / n
            y_mean = sum(y) / n

            numerator = sum((X[i] - x_mean) *  (y[i] - y_mean) for i in range(n))
            denominator = sum((X[i] - x_mean) ** 2 for i in range(n))

            self.w = numerator / denominator
            self.b = y_mean - self.w * x_mean
            return self




