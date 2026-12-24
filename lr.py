import random 
import math


random.seed(42)

TRUE_W = 3.0
TRUE_B = 7.0

N_SAMPlES = 100


X = [random.uniform(0, 10) for _ in range(N_SAMPlES)]

y = [TRUE_W * x + TRUE_B + random.gauss(0, 2.0) for x in X]

# print(f"Generated {N_SAMPlES} samples")
# print(f"True relationship: y = {TRUE_W}x + {TRUE_B} (+ noise)")
# print(f"First 5 points: {[(round(X[i], 2), round(y[i], 2)) for i in range(5)]}")



class LinearRegression:
      def __init__(self, learning_rate = 0.01):
            self.w = 0.0
            self.b = 0.0
            self.lr = learning_rate
            self.cost_history = []


      def predict(self, X):
            return [self.w * x + self.b for x in X]
      
      def compute_cost(self, X, y):
            predictions = self.predict(X)
            n = len(y)
            cost = sum((pred - act) ** 2 for pred, act in zip(predictions, y))/n
            return cost
      
      def compute_gradient(self, X, y):
            predictions = self.predict(X)
            n = len(y)

            dw = (2 / n) * sum((pred - act) * x for pred, act, x in zip(predictions, y, X))
            db = (2 / n) * sum(pred - act for pred, act in zip(predictions, y))
            return dw, db
      
      def fit(self, X, y, epochs=100, print_every=200):
            for epoch in range(epochs):
                  dw, db = self.compute_gradient(X, y)
                  self.w -= self.lr * dw
                  self.b -= self.lr * db
                  cost = self.compute_cost(X, y)
                  self.cost_history.append(cost)
                  if epoch % print_every == 0:
                        print(f" Epoch {epoch:4d} | Cost: {cost:.4f} | w: {self.w:.4f} | b: {self.b:.4f}")
            return self


      def r_squared(self, X, y):
            predictions = self.predict(X)

            y_mean = sum(y) / len(y)
            ss_res = sum((act - pred) ** 2 for act, pred in zip(y, predictions))
            ss_tots = sum((act - y_mean) ** 2 for act in y)
            return 1- (ss_res/ss_tots)




print("===  Training Linear Regression (Gradient Descent) ===")

model = LinearRegression(learning_rate=0.005)
model.fit(X, y, epochs=100, print_every=200)
print(f"\nLearned: y = {model.w:.4f}x + {model.b:.4f}")
print(f"True:    y = {TRUE_W}x + {TRUE_B}")
print(f"R-squared: {model.r_squared(X, y):.4f}")