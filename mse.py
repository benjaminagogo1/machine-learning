import random 
import math


random.seed(42)

TRUE_W = 3.0
TRUE_B = 7.0

N_SAMPlES = 100


X = [random.uniform(0, 10) for _ in range(N_SAMPlES)]

y = [TRUE_W * x + TRUE_B + random.gauss(0, 2.0) for x in X]

print(f"Generated {N_SAMPlES} samples")
print(f"True relationship: y = {TRUE_W}x + {TRUE_B} (+ noise)")
print(f"First 5 points: {[(round(X[i], 2), round(y[i], 2)) for i in range(5)]}")